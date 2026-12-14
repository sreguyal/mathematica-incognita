"""Objective analysis of submitted checker requests, without model judgments."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

from equational.experiments_diversity.pooled import USAGE_FIELDS, pooled_analysis, summarize_usage
from equational.experiments_diversity.comparison import compare_models
from equational.experiments_diversity.rank_frequency import profile_condition_id, rank_frequency
from equational.exploration.artifacts import read_exploration_artifact
from equational.inference.json_response import json_response
from equational.persistence import digest, write_json
from equational.syntax.formulas import identity_equivalence_key
from equational.syntax.identities import parse_identity


def request_keys(theory_id, tool, arguments):
    """Separate the requested action from the underlying conditional equation.

    Each additional law is universally quantified independently. Its variable
    names therefore need not agree with those of the other laws or conclusion.
    Submitted tables use literal carrier labels; no isomorphism is inferred.
    """
    if tool not in ("check_entailment", "check_countermodel"):
        raise ValueError("unknown checker tool")
    request = json_response(arguments)
    required = {"conclusion", "table"} if tool == "check_countermodel" else {"conclusion"}
    if not isinstance(request, dict) or not required <= request.keys() or request.keys() - required - {"assumptions"}:
        raise ValueError("invalid checker request fields")
    assumptions = request.get("assumptions", [])
    if not isinstance(assumptions, list) or len(assumptions) > 3:
        raise ValueError("assumptions must be an array of at most three equations")
    normalize = lambda text: identity_equivalence_key(parse_identity(text))
    statement = {"theory_id": theory_id, "conclusion": normalize(request["conclusion"]),
                 "assumptions": sorted({normalize(a) for a in assumptions})}
    table = request.get("table")
    if tool == "check_countermodel":
        if (not isinstance(table, list) or not table
                or any(not isinstance(row, list) or len(row) != len(table) for row in table)
                or any(type(entry) is not int or not 0 <= entry < len(table) for row in table for entry in row)):
            raise ValueError("invalid submitted operation table")
    return digest({**statement, "tool": tool, "table": table}), digest(statement), request


def load_runs(inputs):
    """Read and validate checker-enabled exploration artifacts."""
    paths = []
    for source in inputs:
        source = Path(source)
        if source.is_dir():
            # Preserve collection order on reanalysis. Also retain any artifact
            # saved just before an interruption prevented the manifest update.
            manifest = source / "run.json"
            saved = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
            ordered = [source / row["artifact"] for row in saved.get("runs", [])]
            paths.extend(dict.fromkeys([*ordered, *sorted((source / "artifacts").glob("*.json"))]))
        else:
            paths.append(source)
    if not paths:
        raise ValueError("no exploration artifacts found")
    runs, seen, plans = [], set(), {}
    for path in paths:
        artifact = read_exploration_artifact(path)
        if artifact.artifact_id in seen:
            continue
        seen.add(artifact.artifact_id)
        quota = artifact.settings["settings"]["checker_quota"]
        if type(quota) is not int or quota < 1:
            raise ValueError(f"checker-free exploration is not diversity experiment data: {path}")
        transcript_path = path.parent.parent / artifact.origin["transcript"]
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
        if (transcript["theory_id"] != artifact.origin["theory_id"]
                or transcript["model"] != artifact.model or transcript["checker_quota"] != quota
                or transcript["repetition"] != artifact.origin["repetition"]):
            raise ValueError(f"artifact and checker transcript disagree: {path}")
        condition = {"checker_quota": quota, "certification": artifact.settings["certification"],
                     "output_token_budget": artifact.settings["policy"]["max_tokens"],
                     "prompt_sha256": artifact.prompt_sha256, "reasoning": artifact.settings["policy"]["reasoning"]}
        plan_path = path.parent.parent / "plan.json"
        if plan_path not in plans:
            plans[plan_path] = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
        names = {row["id"]: row["name"] for row in plans[plan_path].get("theories", [])}
        runs.append({
            "run_id": f"E{len(runs) + 1:02d}", "artifact_id": artifact.artifact_id,
            "artifact_path": str(path.resolve()), "transcript_path": str(transcript_path.resolve()),
            "theory_id": artifact.origin["theory_id"], "theory": artifact.theory,
            "theory_name": names.get(artifact.origin["theory_id"], artifact.origin["theory_id"]),
            "model": artifact.model, "repetition": artifact.origin["repetition"],
            "requested_service_tier": plans[plan_path].get("service_tiers", {}).get(artifact.model),
            "status": artifact.status, "error": artifact.origin.get("error"),
            "condition_id": digest(condition), "condition": condition,
            "profile_condition_id": profile_condition_id(condition, artifact.prompt, artifact.theory),
            "policy": artifact.settings["policy"], "checks_used": transcript["checks_used"],
            "usage": summarize_usage(artifact.usage),
            "output_tokens_remaining": artifact.origin.get("output_tokens_remaining"),
            "checks": transcript["checks"],
        })
    return runs


def summarize(runs):
    """Count every logged submission, including failed runs and bad requests."""
    queries, summaries, memberships = [], [], {}
    request_groups = defaultdict(list)
    for run in runs:
        first_requests, first_statements, resolved, proved, refuted = {}, {}, set(), set(), set()
        rows = []
        for index, check in enumerate(run["checks"], 1):
            if "response" not in check:
                raise ValueError("expected current checker logs with separate response and result fields")
            function = check["tool_call"]["function"]
            result = check["result"]
            status = result["status"]
            if status not in {"proved", "refuted", "unresolved", "invalid_countermodel", "invalid_request", "quota_exhausted"}:
                raise ValueError(f"unknown checker status: {status}")
            query_id = f"{run['run_id']}-Q{index:03d}"
            key = statement = None
            request, normalization_error = {}, None
            if status not in ("invalid_request", "quota_exhausted"):
                try:
                    key, statement, request = request_keys(run["theory_id"], function["name"], function["arguments"])
                except (ValueError, TypeError, KeyError, RecursionError) as exc:
                    # A supposedly valid saved request must not silently vanish
                    # from the objective statistics because of a parser mismatch.
                    raise ValueError(f"cannot normalize {query_id}: {exc}") from exc
            else:
                normalization_error = status
            is_repeat = key in first_requests if key else None
            first_id = first_requests.get(key) if key else None
            newly_resolved = bool(statement and status in ("proved", "refuted") and statement not in resolved)
            if key:
                first_requests.setdefault(key, query_id)
                first_statements.setdefault(statement, query_id)
                if status in ("proved", "refuted"):
                    resolved.add(statement)
                    (proved if status == "proved" else refuted).add(statement)
            row = {
                "query_id": query_id, "run_id": run["run_id"], "theory_id": run["theory_id"],
                "condition_id": run["condition_id"], "model": run["model"], "index": index,
                "tool": function["name"], "arguments": function["arguments"],
                "conclusion": request.get("conclusion"), "assumptions": request.get("assumptions", []),
                "submitted_table": request.get("table"), "request_key": key, "statement_key": statement,
                "response": check["response"], "status": status, "backend": result.get("backend"),
                "detail": result.get("detail"), "elapsed_seconds": check["elapsed_seconds"],
                "valid_request": key is not None, "normalization_error": normalization_error,
                "is_repeat": is_repeat, "first_occurrence": first_id,
                "newly_resolved": newly_resolved, "cumulative_unique_requests": len(first_requests),
                "cumulative_unique_statements": len(first_statements), "cumulative_resolved_statements": len(resolved),
            }
            rows.append(row)
            if key:
                request_groups[(run["theory_id"], run["condition_id"], key)].append(row)
        queries.extend(rows)
        counts = Counter(row["status"] for row in rows)
        valid = sum(row["valid_request"] for row in rows)
        repeated = valid - len(first_requests)
        summaries.append({
            "run_id": run["run_id"], "theory_id": run["theory_id"], "condition_id": run["condition_id"],
            "model": run["model"], "repetition": run["repetition"], "status": run["status"],
            "checker_quota": run["condition"]["checker_quota"], "checks_used": run["checks_used"],
            "submissions": len(rows), "valid_requests": valid, "unique_requests": len(first_requests),
            "repeated_requests": repeated, "repeat_fraction": repeated / valid if valid else None,
            "unique_statements": len(first_statements), "resolved_statements": len(resolved),
            "proved_statements": len(proved), "refuted_statements": len(refuted),
            "unresolved_calls": counts["unresolved"], "invalid_requests": counts["invalid_request"],
            "invalid_countermodels": counts["invalid_countermodel"], "quota_exhausted": counts["quota_exhausted"],
            "output_tokens_remaining": run.get("output_tokens_remaining"),
            **{f"{name}_{suffix}": run.get("usage", {}).get(name, {"reported": 0, "missing": 1})[suffix]
               for name in USAGE_FIELDS for suffix in ("reported", "missing")},
        })
        memberships[run["run_id"]] = (set(first_requests), set(first_statements), resolved)

    overlaps = []
    for left, right in combinations(runs, 2):
        if (left["theory_id"], left["condition_id"]) != (right["theory_id"], right["condition_id"]):
            continue
        row = {"theory_id": left["theory_id"], "condition_id": left["condition_id"],
               "run_a": left["run_id"], "run_b": right["run_id"],
               "model_a": left["model"], "model_b": right["model"], "same_model": left["model"] == right["model"]}
        for name, a, b in zip(("requests", "statements", "resolved_statements"),
                              memberships[left["run_id"]], memberships[right["run_id"]]):
            row.update({f"{name}_a": len(a), f"{name}_b": len(b), f"shared_{name}": len(a & b),
                        f"{name}_jaccard": len(a & b) / len(a | b) if a | b else None})
        overlaps.append(row)

    frequencies = []
    for (_, _, key), rows in request_groups.items():
        first = rows[0]
        frequencies.append({
            "request_key": key, "statement_key": first["statement_key"],
            "theory_id": first["theory_id"], "condition_id": first["condition_id"],
            "tool": first["tool"], "conclusion": first["conclusion"], "assumptions": first["assumptions"],
            "submitted_table": first["submitted_table"], "occurrences": len(rows),
            "run_count": len({r["run_id"] for r in rows}), "run_ids": sorted({r["run_id"] for r in rows}),
            "query_ids": [r["query_id"] for r in rows], "outcomes": dict(Counter(r["status"] for r in rows)),
        })
    return {"format_version": 3, "experiment": "checker_diversity",
            "runs": [{k: v for k, v in run.items() if k != "checks"} for run in runs],
            "run_summary": summaries, "queries": queries, "query_counts": frequencies, "overlap": overlaps,
            **pooled_analysis(runs, queries, summaries, overlaps), **compare_models(runs, queries),
            **rank_frequency(runs, queries)}


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def analyze_explorations(inputs, *, output):
    """Create a fresh report from checker artifacts; perform no inference calls."""
    output = Path(output)
    if output.exists():
        raise ValueError("analysis output directory must be new")
    report = summarize(load_runs(inputs))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "report.json", report)
    for field, filename, empty_fields in (
        ("run_summary", "runs.csv", ("run_id",)),
        ("queries", "query_sequence.csv", ("query_id", "run_id", "index", "request_key", "status")),
        ("query_counts", "query_counts.csv", ("request_key", "occurrences", "run_count", "run_ids")),
        ("overlap", "query_overlap.csv", ("run_a", "run_b", "shared_requests", "requests_jaccard")),
        ("statement_counts", "statement_counts.csv", ("group_id", "statement_key", "run_count", "runs_total")),
        ("pooled_curve", "pooled_curve.csv", ("group_id", "metric", "pool_size", "expected_distinct", "expected_added")),
        ("group_summary", "group_summary.csv", ("group_id", "theory_name", "runs", "pooled_statements")),
        ("comparison_curves", "comparison_curves.csv", ("comparison_id", "view", "model", "pool_size", "expected_distinct")),
        ("mixed_pools", "mixed_pools.csv", ("comparison_id", "view", "allocation", "gain_over_best_single")),
        ("model_switches", "model_switches.csv", ("comparison_id", "view", "base_model", "next_model", "switch_gain")),
        ("frequency_spectrum", "frequency_spectrum.csv", ("comparison_id", "view", "model", "runs_containing", "statements")),
        ("call_rank_cells", "call_rank_cells.csv", ("theory_id", "condition_id", "model", "unique_calls", "counted_calls")),
        ("call_rank_frequency", "call_rank_frequency.csv", ("theory_id", "condition_id", "model", "rank", "occurrences", "proportion")),
        ("call_rank_mean", "call_rank_mean.csv", ("profile_condition_id", "model", "rank", "theories", "mean_proportion")),
    ):
        rows = report[field]
        write_csv(output / filename, rows, tuple(rows[0]) if rows else empty_fields)
    from equational.experiments_diversity.plots import plot_groups
    plots = plot_groups(report, output)
    from equational.experiments_diversity.comparison_plots import comparison_figures, comparison_markdown
    comparison_paths = comparison_figures(report, output)
    from equational.experiments_diversity.rank_frequency import rank_frequency_figures, rank_frequency_markdown
    rank_paths = rank_frequency_figures(report, output)
    lines = ["# Checker exploration diversity", "",
             "All saved runs are included, including partial or failed explorations. "
             "Comparisons require the same theory, prompt, reasoning setting, quota, solver settings, and output token budget. "
             "Only checker requests, checker outcomes, and usage metadata enter this analysis.", "",
             "Pooled curves give the exact expected union over all subsets of each size from the observed runs. "
             "They do not estimate unseen discoveries or demonstrate saturation beyond this sample. "
             "Investigated statements include well-formed unresolved queries; resolved statements require a proof or verified refutation.", ""]
    lines.extend(rank_frequency_markdown(report, rank_paths))
    lines.extend(comparison_markdown(report, comparison_paths))
    for group in report["group_summary"]:
        jaccard = group["mean_statements_jaccard"]
        overlap_text = f"{jaccard:.1%}" if jaccard is not None else "undefined"
        lines.extend((f"## {group['theory_name']} — {group['model']}", "",
                      f"{group['runs']} runs; {group['succeeded_runs']} completed final accounts; "
                      f"{group['checks_used']} checks ({group['mean_checks_used']:.1f} per run). "
                      f"{group['quota_used_runs']} runs used their full checker quota.", "",
                      f"The pool contains **{group['pooled_statements']} distinct investigated statements** "
                      f"and **{group['pooled_resolved_statements']} resolved statements**. "
                      f"{group['singleton_statements']} statements occur in one run; "
                      f"{group['statements_in_every_run']} occur in every run. "
                      f"Mean pairwise statement Jaccard: **{overlap_text}** ({group['pair_count']} dependent pairs).", "",
                      f"A single run investigates {group['mean_statements_per_run']:.2f} distinct statements on average. "
                      f"The last run adds an average of {group['last_run_added_statements']:.2f} investigated "
                      f"and {group['last_run_added_resolved_statements']:.2f} resolved statements to the other observed runs.", "",
                      f"Unresolved calls: {group['unresolved_calls']}; malformed calls: {group['invalid_requests']}; "
                      f"invalid submitted countermodels: {group['invalid_countermodels']}.", "",
                      f"Reported output tokens: {group['completion_tokens_reported']:,}; "
                      f"input tokens: {group['prompt_tokens_reported']:,}; cost: ${group['cost_reported']:.4f}. "
                      f"Missing accounting entries: output {group['completion_tokens_missing']}, "
                      f"input {group['prompt_tokens_missing']}, cost {group['cost_missing']}. "
                      "Reasoning tokens are already included in output tokens.", "",
                      f"![Checker summary for {group['theory_name']}]({plots[group['group_id']]})", ""))
        top = [row for row in report["statement_counts"] if row["group_id"] == group["group_id"]][:10]
        lines.extend(("Most frequent submitted statements (one count per run):", "",
                      "| Conclusion | Additional laws | Runs | Proved in | Refuted in | Unresolved in |",
                      "| --- | --- | --- | --- | --- | --- |"))
        for row in top:
            assumptions = "; ".join(row["assumptions"]) or "none"
            lines.append(f"| `{row['conclusion']}` | {assumptions} | {row['run_count']}/{row['runs_total']} | "
                         f"{row['proved_run_count']} | {row['refuted_run_count']} | {row['unresolved_run_count']} |")
        lines.append("")
    lines.extend(("## Runs", "",
                  "| Run | Model | Status | Checks used / quota | Unique requests | Repeats | Resolved statements | Output tokens | Reported cost |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"))
    for row in report["run_summary"]:
        lines.append(f"| {row['run_id']} | {row['model']} | {row['status']} | "
                     f"{row['checks_used']} / {row['checker_quota']} | {row['unique_requests']} | "
                     f"{row['repeated_requests']} | {row['resolved_statements']} | "
                     f"{row['completion_tokens_reported']:,} | ${row['cost_reported']:.4f} |")
    lines.extend(("", "`query_sequence.csv` preserves every logged submission and cumulative counts. "
                  "Invalid requests and quota-exhausted calls are recorded but excluded from normalized overlap. "
                  "Unresolved checks are not refutations; invalid countermodels do not resolve a statement.", "",
                  "Request identity includes the tool and any submitted table. Statement identity uses only "
                  "the theory, normalized additional laws, and conclusion. Solver-returned tables never define "
                  "request identity. Repetition describes behavior, not whether a repeated check was useful.", "",
                  "Jaccard is intersection size divided by union size; an empty union is left blank. "
                  "Pairs sharing a run are not independent observations. Topic tagging is optional and separate.", ""))
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
