"""Optional topic labels for checker requests; outcomes never enter the judge prompt."""

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

from equational.experiments_diversity.analysis import write_csv
from equational.inference.execution import ExecutionSettings, RequestJob, execute_request, normal_completion
from equational.inference.json_response import json_response
from equational.inference.openrouter import OpenRouterClient
from equational.inference.records import BudgetUnit, ModelRequest, OutputBudget, RequestKind
from equational.inference.tokens import count_tokens
from equational.inference.usage import usage_record
from equational.persistence import write_json
from equational.prompt_templates import render_prompt


def parse_topics(text, query_ids):
    result = json_response(text)
    if not isinstance(result, dict) or set(result) != {"topics", "unclassified_query_ids"} or not isinstance(result["topics"], list):
        raise ValueError("expected topics and unclassified_query_ids")
    allowed = set(query_ids)

    def validate_ids(ids):
        if (not isinstance(ids, list) or any(not isinstance(value, str) for value in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= allowed):
            raise ValueError("query memberships contain duplicate or unknown IDs")
        return set(ids)

    assigned, names = set(), set()
    for index, topic in enumerate(result["topics"], 1):
        if not isinstance(topic, dict) or set(topic) != {"id", "name", "description", "query_ids"}:
            raise ValueError("invalid topic fields")
        if topic["id"] != f"T{index:02d}":
            raise ValueError("topic IDs must be T01, T02, ... in order")
        if any(not isinstance(topic[k], str) or not topic[k].strip() for k in ("name", "description")):
            raise ValueError("topics need nonempty names and descriptions")
        if topic["name"].strip().casefold() in names:
            raise ValueError("duplicate topic name")
        names.add(topic["name"].strip().casefold())
        members = validate_ids(topic["query_ids"])
        if not members:
            raise ValueError("empty topic")
        assigned.update(members)
    unclassified = validate_ids(result["unclassified_query_ids"])
    if assigned & unclassified or assigned | unclassified != allowed:
        raise ValueError("every query must be classified or explicitly unclassified")
    return result


def tag_queries(report_path, *, judge, output, context_tokens, max_attempts=3, client=None):
    """One judge call per theory/condition, tagging distinct requests once.

    The declared tokenizer supplies an estimate, not a provider context-window
    guarantee. Reserve the output budget and 1,024 tokens for request overhead.
    """
    if type(context_tokens) is not int or context_tokens < 1:
        raise ValueError("context_tokens must be positive")
    execution = ExecutionSettings(max_attempts)
    root = Path(output)
    if root.exists():
        raise ValueError("topic output directory must be new")
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("experiment") != "checker_diversity":
        raise ValueError("topic tagging requires a checker diversity report")
    model, policy = judge
    groups = defaultdict(list)
    for row in report["query_counts"]:
        groups[(row["theory_id"], row["condition_id"])].append(row)
    prepared = []
    for index, (scope, rows) in enumerate(sorted(groups.items()), 1):
        runs = [r for r in report["runs"] if (r["theory_id"], r["condition_id"]) == scope]
        # Stable normalized-key order hides chronology and frequency from the judge.
        queries = {f"Q{i:03d}": row for i, row in enumerate(sorted(rows, key=lambda r: r["request_key"]), 1)}
        payload = [{"id": query_id, **{k: row[k] for k in ("tool", "conclusion", "assumptions", "submitted_table")}}
                   for query_id, row in queries.items()]
        prompt = render_prompt("experiments_diversity/prompts/query_topics.md", theory=runs[0]["theory"],
                               queries=json.dumps(payload, ensure_ascii=False))
        estimated = count_tokens(prompt, policy.token_encoding)
        if estimated + policy.max_tokens + 1024 > context_tokens:
            raise ValueError(f"theory {scope[0]} needs approximately {estimated} input tokens plus "
                             f"{policy.max_tokens} output tokens and overhead; choose a larger context or fewer runs")
        prepared.append((f"G{index:02d}", scope, runs, queries, prompt, estimated))
    client = client or (OpenRouterClient.from_env(timeout_seconds=1800) if prepared else None)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "plan.json", {
        "source_report": str(report_path.resolve()), "judge": model, "policy": asdict(policy),
        "context_tokens": context_tokens, "max_attempts": max_attempts,
        "groups": [{"id": p[0], "theory_id": p[1][0], "condition_id": p[1][1],
                    "unique_requests": len(p[3]), "estimated_input_tokens": p[5]} for p in prepared],
    })
    topics, unclassified, calls, counts = [], [], [], []
    labels = defaultdict(list)

    def save(status, error=None):
        write_json(root / "run.json", {"status": status, "error": error, "usage": usage_record(calls)})

    save("running")
    try:
        for group_id, scope, runs, queries, prompt, _ in prepared:
            request = ModelRequest(RequestKind.CHEATSHEET, prompt, OutputBudget(policy.max_tokens, BudgetUnit.TOKENS))
            outcome = execute_request(RequestJob(group_id, model, "query-topics", None, request),
                                      client, policy.execution, execution, root)
            calls.append(outcome)
            if not normal_completion(outcome):
                raise ValueError(f"topic judge failed: {outcome.error or outcome.status}")
            parsed = parse_topics(outcome.completion.content, queries)
            for topic in parsed["topics"]:
                members = [queries[q] for q in topic["query_ids"]]
                topic_id = f"{group_id}-{topic['id']}"
                query_ids = [q for row in members for q in row["query_ids"]]
                run_ids = {r for row in members for r in row["run_ids"]}
                topics.append({"id": topic_id, "name": topic["name"], "description": topic["description"],
                               "theory_id": scope[0], "condition_id": scope[1],
                               "request_keys": [row["request_key"] for row in members], "query_ids": query_ids})
                for query_id in query_ids:
                    labels[query_id].append(topic_id)
                for explorer in [None, *sorted({r["model"] for r in runs})]:
                    eligible = {r["run_id"] for r in runs if explorer is None or r["model"] == explorer}
                    counts.append({"topic_id": topic_id, "topic": topic["name"], "theory_id": scope[0],
                                   "condition_id": scope[1], "model": explorer, "runs_covered": len(run_ids & eligible),
                                   "runs_total": len(eligible), "run_ids": sorted(run_ids & eligible)})
            unclassified.extend(q for query_id in parsed["unclassified_query_ids"] for q in queries[query_id]["query_ids"])
            write_json(root / "topics.json", {"topics": topics, "unclassified_query_ids": unclassified})
        sequence = [{"query_id": q["query_id"], "run_id": q["run_id"], "index": q["index"],
                     "topic_ids": labels[q["query_id"]], "status": q["status"], "response": q["response"],
                     "is_repeat": q["is_repeat"], "newly_resolved": q["newly_resolved"],
                     "classification": "excluded" if not q["valid_request"] else
                     "classified" if labels[q["query_id"]] else "unclassified"}
                    for q in report["queries"]]
        result = {"topics": topics, "unclassified_query_ids": unclassified}
        write_json(root / "topics.json", result)
        write_csv(root / "topic_counts.csv", counts,
                  tuple(counts[0]) if counts else ("topic_id", "topic", "model", "runs_covered", "runs_total"))
        write_csv(root / "topic_sequence.csv", sequence,
                  tuple(sequence[0]) if sequence else ("query_id", "run_id", "index", "topic_ids", "status"))
        save("completed")
        return result
    except Exception as exc:
        save("failed", f"{type(exc).__name__}: {exc}")
        raise
