"""Select certified distinct theories, ranked by sampled model diversity."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from equational.certification.certifier import CertificationSettings, Certifier
from equational.persistence import freeze, write_json
from equational.semantics.enumeration import sample_binary_model_tables
from equational.semantics.solver_outcomes import SolverUnknown
from equational.semantics.tables import model_from_table
from equational.theories.catalogue import AxiomCatalogue
from equational.theories.records import Theory
from equational.theories.selection.small_models import first_table


@dataclass(frozen=True)
class ModelDiversitySettings:
    count: int = 10
    samples_per_size: int = 8
    solver_timeout_ms: int = 5_000
    carrier_sizes: tuple[int, ...] = (4, 5)

    def __post_init__(self):
        if (type(self.count) is not int or self.count < 1
                or type(self.samples_per_size) is not int
                or self.samples_per_size < 1
                or type(self.solver_timeout_ms) is not int
                or self.solver_timeout_ms < 1):
            raise ValueError("model-diversity bounds must be positive integers")
        if self.carrier_sizes != (4, 5):
            raise ValueError("model diversity is defined over carrier sizes 4 and 5")


def _theory(record):
    return Theory(record["name"], freeze(record["formulas"]))


def _sample_profiles(records, settings, progress):
    profiles = {}
    for index, record in enumerate(records, 1):
        theory = _theory(record)
        if progress:
            progress(f"Sampling models {index}/{len(records)}: {theory.name}")
        tables, sizes = set(), []
        for size in settings.carrier_sizes:
            try:
                found, exhausted = sample_binary_model_tables(
                    theory.axioms, carrier_size=size,
                    limit=settings.samples_per_size,
                    solver_timeout_ms=settings.solver_timeout_ms)
                tables.update((size, table) for table in found)
                sizes.append({"carrier_size": size, "models": len(found),
                              "exhausted": exhausted, "status": "sampled"})
            except SolverUnknown as exc:
                sizes.append({"carrier_size": size, "models": 0,
                              "exhausted": False, "status": "unresolved",
                              "detail": str(exc)})
        profiles[theory.id] = {
            "theory": record,
            "tables": tuple(sorted(tables)),
            "sizes": sizes,
        }
    return profiles


class _Jaccard:
    def __init__(self, profiles):
        self.profiles = profiles
        self.theories = {key: _theory(row["theory"]) for key, row in profiles.items()}
        self.models = {}
        self.truth = {}
        self.distances = {}

    def _satisfies(self, theory_id, tagged_table):
        key = (theory_id, tagged_table)
        if key not in self.truth:
            table = tagged_table[1]
            model = self.models.setdefault(tagged_table, model_from_table(table))
            self.truth[key] = all(
                model.satisfies(axiom.formula)
                for axiom in self.theories[theory_id].axioms)
        return self.truth[key]

    def distance(self, left, right):
        key = tuple(sorted((left, right)))
        if key in self.distances:
            return self.distances[key]
        probes = set(self.profiles[left]["tables"]) | set(self.profiles[right]["tables"])
        if not probes:
            raise ValueError("Jaccard comparison needs sampled model tables")
        left_models = {table for table in probes if self._satisfies(left, table)}
        right_models = {table for table in probes if self._satisfies(right, table)}
        union = left_models | right_models
        similarity = len(left_models & right_models) / len(union) if union else 1.0
        self.distances[key] = 1.0 - similarity
        return self.distances[key]


class _PairwiseChecks:
    """Try exact small models, sampled larger models, then mutual entailment."""

    def __init__(self, jaccard, small_masks, settings, progress):
        self.jaccard = jaccard
        self.small_masks = small_masks
        self.checker = Certifier(CertificationSettings(
            max_carrier_size=5, solver_timeout_ms=settings.solver_timeout_ms))
        self.progress = progress
        self.results = {}

    def _witness(self, left, right, tagged_table, method):
        left_holds = self.jaccard._satisfies(left, tagged_table)
        right_holds = self.jaccard._satisfies(right, tagged_table)
        if left_holds == right_holds:
            return None
        return {
            "status": "distinct", "method": method,
            "witness": {
                "carrier_size": tagged_table[0], "table": tagged_table[1],
                "satisfies": left if left_holds else right,
                "violates": right if left_holds else left,
            },
        }

    def compare(self, left, right):
        key = tuple(sorted((left, right)))
        if key not in self.results:
            result = self._compare(*key)
            self.results[key] = {"left": key[0], "right": key[1], **result}
        return self.results[key]

    def _compare(self, left, right):
        for size, a, b in zip((2, 3), self.small_masks[left], self.small_masks[right]):
            if a != b:
                result = self._witness(
                    left, right, (size, first_table(a ^ b, size)), "exact_size_2_3")
                if result is None:
                    raise ValueError("exact model-mask difference failed witness replay")
                return result
        probes = set(self.jaccard.profiles[left]["tables"]) | set(
            self.jaccard.profiles[right]["tables"])
        for tagged_table in sorted(probes):
            result = self._witness(left, right, tagged_table, "sampled_size_4_5")
            if result is not None:
                return result

        theories = self.jaccard.theories
        if self.progress:
            self.progress(f"Checking mutual entailment: {theories[left].name}, {theories[right].name}")
        directions = []
        for source, target in ((left, right), (right, left)):
            checks = []
            directions.append({"source": source, "target": target, "checks": checks})
            for formula in theories[target].formulas:
                check = self.checker.check(theories[source].axioms, formula)
                checks.append(asdict(check))
                if check.status == "refuted":
                    result = self._witness(
                        left, right, (len(check.countermodel), check.countermodel), "mutual_entailment")
                    if result is None:
                        raise ValueError("entailment refutation failed theory distinction replay")
                    return {**result, "directions": directions}
        proved = all(check["status"] == "proved" for d in directions for check in d["checks"])
        return {"status": "equivalent" if proved else "unresolved",
                "method": "mutual_entailment", "directions": directions}


def select_model_diverse(source, *, settings=ModelDiversitySettings(), progress=None):
    records = source.get("selected", source.get("theories"))
    if not isinstance(records, list) or not records:
        raise ValueError("model diversity needs a nonempty selected/theories list")
    if settings.count > len(records):
        raise ValueError("requested more diverse theories than candidates")
    catalogue = AxiomCatalogue()
    small_masks = {record["id"]: catalogue.common_masks(_theory(record).axioms)
                   for record in records}
    profiles = _sample_profiles(records, settings, progress)
    eligible = [record for record in records if profiles[record["id"]]["tables"]]
    if settings.count > len(eligible):
        raise ValueError("too few theories produced model samples")
    jaccard = _Jaccard(profiles)
    comparisons = _PairwiseChecks(jaccard, small_masks, settings, progress)
    remaining = list(eligible)
    selected, steps, equivalent = [], [], {}
    while remaining and len(selected) < settings.count:
        if not selected:
            chosen = remaining[0]
            distance = None
        else:
            ranked = []
            for record in remaining:
                distances = [jaccard.distance(record["id"], old["id"])
                             for old in selected]
                ranked.append((min(distances), record["id"], record))
            chosen = None
            # Certify candidates in rank order, so lower-ranked alternatives do
            # not trigger entailment searches once a distinct choice is found.
            for distance, _, record in sorted(ranked, key=lambda row: (row[0], row[1]), reverse=True):
                checks = [comparisons.compare(record["id"], old["id"]) for old in selected]
                duplicate = next((old for old, check in zip(selected, checks)
                                  if check["status"] == "equivalent"), None)
                if duplicate is not None:
                    equivalent[record["id"]] = duplicate["id"]
                    continue
                if all(check["status"] == "distinct" for check in checks):
                    chosen = record
                    break
            remaining = [record for record in remaining if record["id"] not in equivalent]
            if chosen is None:
                break
        remaining.remove(chosen)
        selected.append(chosen)
        steps.append({"theory_id": chosen["id"], "theory_name": chosen["name"],
                      "minimum_distance_to_previous": distance})
        if progress:
            progress(f"Selected {len(selected)}/{settings.count}: {chosen['name']}")
    matrix = [{"left": left["id"], "right": right["id"],
               "jaccard_distance": jaccard.distance(left["id"], right["id"]),
               "distinction": comparisons.compare(left["id"], right["id"])}
              for i, left in enumerate(selected) for right in selected[i + 1:]]
    return {
        "format_version": 1,
        "artifact_type": "sampled_model_jaccard_selection",
        "settings": asdict(settings),
        "candidate_count": len(records),
        "eligible_count": len(eligible),
        "shortfall": settings.count - len(selected),
        "theories": selected,
        "equivalent_candidates": equivalent,
        "pairwise_screening": {
            "exact_model_sizes": [2, 3],
            "distinct_small_model_profiles": len(set(small_masks.values())),
            "checks_by_method": dict(Counter(row["method"] for row in comparisons.results.values())),
            "checks_by_status": dict(Counter(row["status"] for row in comparisons.results.values())),
            "entailment_settings": asdict(comparisons.checker.settings),
            "entailment_checks": [row for row in comparisons.results.values()
                                  if row["method"] == "mutual_entailment"],
        },
        "selection_steps": steps,
        "selected_pairwise_distances": matrix,
        "model_profiles": [profiles[record["id"]] for record in records],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--samples-per-size", type=int, default=8)
    parser.add_argument("--solver-timeout-ms", type=int, default=5_000)
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = select_model_diverse(source, settings=ModelDiversitySettings(
        count=args.count, samples_per_size=args.samples_per_size,
        solver_timeout_ms=args.solver_timeout_ms),
        progress=lambda message: print(message, flush=True))
    write_json(args.output, result)
    print(json.dumps({"selected": len(result["theories"]),
                      "eligible": result["eligible_count"],
                      "shortfall": result["shortfall"]}, indent=2))


if __name__ == "__main__":
    main()
