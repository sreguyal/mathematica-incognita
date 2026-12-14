"""Pool comparisons between models, using only checker-resolved statements."""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, prod
from statistics import mean

from equational.experiments_diversity.pooled import accumulation_curve


def mixed_coverage(sets_by_model, allocation):
    """Exact expected union when sampling without replacement within each model.

    Pools from different models are sampled independently. Statements within a
    run need not be independent. A zero allocation contributes no discoveries.
    """
    frequencies = {}
    for model, size in allocation.items():
        if model not in sets_by_model or type(size) is not int or not 0 <= size <= len(sets_by_model[model]):
            raise ValueError("pool sizes must be integers between zero and the available runs")
        frequencies[model] = Counter(item for items in sets_by_model[model] for item in set(items))
    items = set().union(*(set(counts) for counts in frequencies.values()))
    return sum(1 - prod(comb(len(sets_by_model[model]) - frequencies[model][item], size)
                        / comb(len(sets_by_model[model]), size)
                        for model, size in allocation.items()) for item in items)


def compare_models(runs, queries):
    """Compare complete runs and a sensitivity view capped at ten submissions.

    Missing/failed/zero-check runs remain in the sample. Prefix filtering happens
    before deduplication and resolution, so a later proof cannot leak backward.
    Five runs per component model defines mixtures; switching follows five runs.
    """
    groups, queries_by_run = defaultdict(list), defaultdict(list)
    for run in runs:
        groups[(run["theory_id"], run["condition_id"])].append(run)
    for query in queries:
        queries_by_run[query["run_id"]].append(query)
    curves, mixtures, switches, spectra = [], [], [], []
    for number, ((theory, condition), members) in enumerate(groups.items(), 1):
        common = {"comparison_id": f"T{number:02d}", "theory_id": theory, "condition_id": condition,
                  "theory_name": members[0].get("theory_name", theory)}
        by_model = defaultdict(list)
        for run in members:
            by_model[run["model"]].append(run)
        models = list(by_model)

        def effort(allocation):
            result = {"expected_full_run_checks": sum(size * mean(r["checks_used"] for r in by_model[model])
                                                       for model, size in allocation.items())}
            for metric in ("completion_tokens", "cost"):
                values = [(size, [r.get("usage", {}).get(metric, {"reported": 0, "missing": 1})
                                  for r in by_model[model]]) for model, size in allocation.items() if size]
                result[f"expected_full_run_{metric}"] = (None if any(v["missing"] for _, vals in values for v in vals)
                    else sum(size * mean(v["reported"] for v in vals) for size, vals in values))
            return result

        for view, limit in (("all_checks", None), ("first_10_checks", 10)):
            scope = {**common, "view": view}
            sets = {model: [{q["statement_key"] for q in queries_by_run[run["run_id"]]
                            if q["valid_request"] and q["status"] in {"proved", "refuted"}
                            and (limit is None or q["index"] <= limit)} for run in model_runs]
                    for model, model_runs in by_model.items()}
            catalog = set().union(*(items for model_sets in sets.values() for items in model_sets))
            homogeneous = {model: accumulation_curve(model_sets) for model, model_sets in sets.items()}
            for model, model_sets in sets.items():
                curves.extend({**scope, "model": model, "runs": len(model_sets), **row,
                               **effort({model: row["pool_size"]})} for row in homogeneous[model])
                frequencies = Counter(item for items in model_sets for item in items)
                spectrum = Counter(frequencies[item] for item in catalog)
                spectra.extend({**scope, "model": model, "runs_total": len(model_sets),
                                "runs_containing": frequency, "statements": spectrum[frequency]}
                               for frequency in range(len(model_sets) + 1))
            # Compare all model pairs, and an equal mixture of all three when available.
            sizes = [2] + ([3] if len(models) >= 3 else [])
            for size in sizes:
                for chosen in combinations(models, size):
                    allocation = {model: 5 for model in chosen}
                    total = sum(allocation.values())
                    if any(len(sets[model]) < total for model in chosen):
                        continue  # Each component needs the corresponding pure-pool baseline.
                    pure = {model: rows[total]["expected_distinct"] for model, rows in homogeneous.items()
                            if len(rows) > total}
                    best = max(pure, key=pure.get)
                    covered = mixed_coverage(sets, allocation)
                    mixtures.append({**scope, "allocation": allocation, "pool_size": total,
                                     "expected_distinct": covered, "homogeneous_coverage": pure,
                                     "best_single_model": best, "best_single_coverage": pure[best],
                                     "gain_over_best_single": covered - pure[best],
                                     "gain_over_best_component": covered - max(pure[model] for model in chosen),
                                     **effort(allocation)})
            for base in models:
                if len(sets[base]) < 6:
                    continue
                existing = homogeneous[base][5]["expected_distinct"]
                another_same = homogeneous[base][6]["expected_distinct"] - existing
                for following in models:
                    allocation = {base: 6} if following == base else {base: 5, following: 1}
                    added = another_same if following == base else mixed_coverage(sets, allocation) - existing
                    switches.append({**scope, "base_model": base, "next_model": following, "existing_runs": 5,
                                     "expected_added": added, "another_same_model_added": another_same,
                                     "switch_gain": added - another_same})
    return {"comparison_curves": curves, "mixed_pools": mixtures, "model_switches": switches,
            "frequency_spectrum": spectra}
