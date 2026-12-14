"""Deterministic coverage statistics for sets of submitted checker statements."""

from collections import Counter, defaultdict
from math import comb
from statistics import mean, median


USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens", "cost")


def summarize_usage(usages):
    """Keep missing accounting distinct from a reported zero."""
    result = {"attempts": len(usages)}
    for name in USAGE_FIELDS:
        values = [row.get(name) if row else None for row in usages]
        result[name] = {"reported": sum(v for v in values if v is not None),
                        "missing": sum(v is None for v in values)}
    return result


def accumulation_curve(sets):
    """Exact mean union size over all equally likely subsets, at every size.

    A statement present in f of n runs is absent from a size-k pool in
    comb(n-f, k) of the comb(n, k) possible subsets. Linearity of expectation
    gives the mean without sampling orders or assuming statement independence.
    This describes the observed runs; it does not estimate unseen discoveries.
    """
    n = len(sets)
    frequencies = Counter(item for items in sets for item in items)
    frequency_counts = Counter(frequencies.values())
    result, previous = [], 0.0
    for size in range(n + 1):
        denominator = comb(n, size)
        expected = sum(count * (1 - comb(n - frequency, size) / denominator)
                       for frequency, count in frequency_counts.items())
        result.append({"pool_size": size, "expected_distinct": expected,
                       "expected_added": expected - previous if size else 0.0})
        previous = expected
    return result


def pooled_analysis(runs, queries, summaries, overlaps):
    """Group by theory, comparison condition and explorer; count each run once."""
    groups, by_run = defaultdict(list), defaultdict(list)
    summary_by_run = {row["run_id"]: row for row in summaries}
    for run in runs:
        groups[(run["theory_id"], run["condition_id"], run["model"])].append(run)
    for query in queries:
        by_run[query["run_id"]].append(query)
    statements, curves, group_summaries = [], [], []
    for index, (scope, members) in enumerate(groups.items(), 1):
        theory, condition, model = scope
        common = {"group_id": f"G{index:02d}", "theory_id": theory, "condition_id": condition, "model": model}
        run_ids = {run["run_id"] for run in members}
        statement_queries = defaultdict(list)
        sets = {name: [] for name in ("statements", "resolved_statements", "proved_statements", "refuted_statements")}
        for run in members:
            valid = [q for q in by_run[run["run_id"]] if q["valid_request"]]
            for query in valid:
                statement_queries[query["statement_key"]].append(query)
            for name, statuses in (("statements", None), ("resolved_statements", {"proved", "refuted"}),
                                   ("proved_statements", {"proved"}), ("refuted_statements", {"refuted"})):
                sets[name].append({q["statement_key"] for q in valid if statuses is None or q["status"] in statuses})
        group_statements = []
        for key, occurrences in statement_queries.items():
            first = occurrences[0]
            containing = {q["run_id"] for q in occurrences}
            row = {**common, "statement_key": key, "conclusion": first["conclusion"],
                   "assumptions": first["assumptions"], "occurrences": len(occurrences),
                   "run_count": len(containing), "runs_total": len(members),
                   "run_fraction": len(containing) / len(members), "run_ids": sorted(containing),
                   "request_keys": sorted({q["request_key"] for q in occurrences}),
                   "query_ids": [q["query_id"] for q in occurrences],
                   "outcomes": dict(Counter(q["status"] for q in occurrences))}
            for status in ("proved", "refuted", "unresolved"):
                row[f"{status}_run_count"] = len({q["run_id"] for q in occurrences if q["status"] == status})
            row["resolved_run_count"] = len({q["run_id"] for q in occurrences if q["status"] in {"proved", "refuted"}})
            group_statements.append(row)
        statements.extend(sorted(group_statements, key=lambda r: (-r["run_count"], r["statement_key"])))
        group_curves = {}
        for name, items in sets.items():
            group_curves[name] = accumulation_curve(items)
            curves.extend({**common, "metric": name, **row} for row in group_curves[name])
        selected = [summary_by_run[run["run_id"]] for run in members]
        pairs = [row for row in overlaps if row["run_a"] in run_ids and row["run_b"] in run_ids]
        summary = {**common, "theory_name": members[0].get("theory_name", theory),
                   "runs": len(members), "succeeded_runs": sum(run["status"] == "succeeded" for run in members),
                   "checks_used": sum(row["checks_used"] for row in selected),
                   "mean_checks_used": mean(row["checks_used"] for row in selected),
                   "quota_used_runs": sum(row["checks_used"] == row["checker_quota"] for row in selected),
                   "valid_requests": sum(row["valid_requests"] for row in selected),
                   "repeated_requests": sum(row["repeated_requests"] for row in selected),
                   "invalid_requests": sum(row["invalid_requests"] for row in selected),
                   "invalid_countermodels": sum(row["invalid_countermodels"] for row in selected),
                   "unresolved_calls": sum(row["unresolved_calls"] for row in selected),
                   "singleton_statements": sum(row["run_count"] == 1 for row in group_statements),
                   "statements_in_every_run": sum(row["run_count"] == len(members) for row in group_statements),
                   "pair_count": len(pairs)}
        for name, curve in group_curves.items():
            summary[f"pooled_{name}"] = int(curve[-1]["expected_distinct"])
            summary[f"mean_{name}_per_run"] = curve[1]["expected_distinct"]
            summary[f"last_run_added_{name}"] = curve[-1]["expected_added"]
        for name in ("requests", "statements", "resolved_statements"):
            values = [p[f"{name}_jaccard"] for p in pairs if p[f"{name}_jaccard"] is not None]
            summary[f"mean_{name}_jaccard"] = mean(values) if values else None
            summary[f"median_{name}_jaccard"] = median(values) if values else None
        for name in USAGE_FIELDS:
            for suffix in ("reported", "missing"):
                summary[f"{name}_{suffix}"] = sum(row.get(f"{name}_{suffix}", 0) for row in selected)
        group_summaries.append(summary)
    return {"statement_counts": statements, "pooled_curve": curves, "group_summary": group_summaries}
