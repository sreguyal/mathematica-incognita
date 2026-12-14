"""Characterize bounded rewrite graphs for selected theory records."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from equational.persistence import freeze, write_json
from equational.theories.characterization import characterize_consequences
from equational.theories.records import Theory


@dataclass(frozen=True)
class BoundedRewriteSettings:
    max_intermediate_nodes: int = 11
    min_nontrivial_consequences: int = 50
    min_last_consequence_distance: int = 6

    def __post_init__(self):
        if (type(self.max_intermediate_nodes) is not int
                or self.max_intermediate_nodes < 7
                or self.max_intermediate_nodes % 2 == 0):
            raise ValueError("intermediate-node bound must be an odd integer at least 7")
        if (type(self.min_nontrivial_consequences) is not int
                or self.min_nontrivial_consequences < 0):
            raise ValueError("minimum consequence count must be a nonnegative integer")
        if (type(self.min_last_consequence_distance) is not int
                or not 1 <= self.min_last_consequence_distance <= 20):
            raise ValueError("minimum last consequence distance must be in 1..20")


def _filter_result(profile, settings):
    last_distance = max(
        (int(distance) for distance, count
         in profile["nontrivial_counts_by_distance"].items() if count),
        default=0,
    )
    rejected_by = []
    if profile["nontrivial_consequence_count"] < settings.min_nontrivial_consequences:
        rejected_by.append("too_few_nontrivial_consequences")
    if last_distance < settings.min_last_consequence_distance:
        rejected_by.append("saturates_too_early")
    return last_distance, rejected_by


def characterize_survivors(selection, *, settings=BoundedRewriteSettings(), progress=None):
    survivors = selection["survivors"]
    results, selected = [], []
    counts = Counter(source_survivors=len(survivors))
    for index, record in enumerate(survivors, 1):
        if progress:
            progress(f"Characterizing {index}/{len(survivors)}: {record['name']}")
        theory = Theory(record["name"], freeze(record["formulas"]))
        profile = characterize_consequences(
            theory, max_intermediate_nodes=settings.max_intermediate_nodes)
        last_distance, rejected_by = _filter_result(profile, settings)
        for reason in rejected_by:
            counts[reason] += 1
        if not rejected_by:
            counts["selected"] += 1
            selected.append(record)
        results.append({"theory": record, "bounded_rewrites": profile,
                        "last_nontrivial_consequence_distance": last_distance,
                        "accepted": not rejected_by, "rejected_by": rejected_by})
    return {
        "format_version": 1,
        "artifact_type": "bounded_rewrite_characterization",
        "settings": asdict(settings),
        "source_selection": {
            "artifact_type": selection.get("artifact_type"),
            "survivor_count": len(survivors),
        },
        "bounds": results[0]["bounded_rewrites"]["bounds"] if results else None,
        "counts": dict(counts),
        "selected": selected,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-intermediate-nodes", type=int, default=11)
    parser.add_argument("--min-nontrivial-consequences", type=int, default=50)
    parser.add_argument("--min-last-consequence-distance", type=int, default=6)
    args = parser.parse_args()
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    settings = BoundedRewriteSettings(
        max_intermediate_nodes=args.max_intermediate_nodes,
        min_nontrivial_consequences=args.min_nontrivial_consequences,
        min_last_consequence_distance=args.min_last_consequence_distance,
    )
    result = characterize_survivors(
        selection, settings=settings,
        progress=lambda message: print(message, flush=True))
    write_json(args.output, result)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
