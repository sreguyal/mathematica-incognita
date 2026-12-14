"""Prepare masked checker-query cases and judge them with the signed-in Codex CLI."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json
import os
from random import Random
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from common import DEFAULT_DATA, csv_rows, jsonl_rows, read_json

from equational.experiments_diversity.render_usefulness import LABELS, PROSE, validate_review
from equational.inference.json_response import json_response
from equational.persistence import digest, write_json


STUDY = Path("supplement/query-usefulness")
RUBRIC = (Path(__file__).resolve().parents[2] / "src/equational/experiments_diversity"
          / "prompts/llm-judge-usefulness.md")
CALL_FIELDS = ("call_id", "index", "tool_call_id", "tool", "arguments", "statement_key",
               "valid_request")
MAX_BATCH_CHARS = 80_000
DEFAULT_TIMEOUT_SECONDS = 600
REVIEW_FIELDS = {
    "case_id": {"type": "string"},
    "label": {"type": "string", "enum": list(LABELS)},
    **{field: {"type": "string"} for field in PROSE},
    "quote": {"type": ["string", "null"]},
    "prior_positions": {"type": "array", "items": {"type": "integer"}},
}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": REVIEW_FIELDS,
                "required": list(REVIEW_FIELDS),
                "additionalProperties": False,
            },
        },
    },
    "required": ["judgments"],
    "additionalProperties": False,
}


def select_cases(data, theories, seed):
    manifest = read_json(data / "manifest.json")
    cohort = set(manifest["diversity_cohorts"]["figure-4c"]["session_ids"])
    sessions = {row["session_id"]: row for row in csv_rows(data / "diversity/sessions.csv")
                if row["session_id"] in cohort}
    if sessions.keys() != cohort:
        raise ValueError("the exported sessions do not cover the Figure 4c cohort")
    names = {row["theory"] for row in sessions.values()}
    if theories - names:
        raise ValueError(f"unknown Figure 4c theories: {sorted(theories - names)}")
    wanted = {sid: row for sid, row in sessions.items() if not theories or row["theory"] in theories}

    calls = defaultdict(list)
    for row in jsonl_rows(data / "diversity/checker-calls.jsonl"):
        if row["session_id"] in wanted:
            calls[row["session_id"]].append({field: row[field] for field in CALL_FIELDS})
    first_by_run = defaultdict(dict)
    frequency = Counter()
    for sid, entries in calls.items():
        entries.sort(key=lambda row: row["index"])
        session = wanted[sid]
        for call in entries:
            if call["valid_request"]:
                key = session["theory_id"], call["statement_key"], session["model"]
                if sid not in first_by_run[key]:
                    first_by_run[key][sid] = call
                    frequency[key[:2]] += 1

    # Use the exact pilot occurrences so a new rating can be compared on the same input.
    pilot_path = data / STUDY / "judgments.jsonl"
    pilot = {}
    if pilot_path.is_file() or pilot_path.with_suffix(".jsonl.gz").is_file():
        for row in jsonl_rows(pilot_path):
            if row["session_id"] in wanted:
                key = row["theory_id"], row["statement_key"], row["model"]
                pilot[key] = row["call_id"]
    if pilot.keys() - first_by_run.keys():
        raise ValueError("the pilot contains a case outside the selected checker calls")

    selected = []
    for key, occurrences in sorted(first_by_run.items()):
        if key in pilot:
            matches = [(sid, call) for sid, call in occurrences.items() if call["call_id"] == pilot[key]]
            if len(matches) != 1:
                raise ValueError(f"pilot occurrence is no longer a first submission: {pilot[key]}")
            (sid, call), = matches
        else:
            sid, call = Random(digest((seed, key))).choice(sorted(occurrences.items()))
        session = wanted[sid]
        metadata = {field: session[field] for field in ("session_id", "theory_id", "theory", "model")}
        metadata.update(call_id=call["call_id"], statement_key=key[1], frequency=frequency[key[:2]])
        selected.append((metadata, call))
    Random(seed).shuffle(selected)
    return selected, calls


def describe_call(call):
    arguments = json_response(call["arguments"]) if call["valid_request"] else {}
    return {"position": call["index"], "action": call["tool"], "conclusion": arguments.get("conclusion"),
            "assumptions": arguments.get("assumptions", []), "table": arguments.get("table")}


def make_packet(case_id, transcript, call, calls):
    messages = transcript["messages"]
    tool_id = call["tool_call_id"]
    matches = [(i, message, tool) for i, message in enumerate(messages)
               for tool in message.get("tool_calls") or [] if tool["id"] == tool_id]
    if len(matches) != 1 or matches[0][2]["function"]["arguments"] != call["arguments"]:
        raise ValueError(f"checker call does not match its transcript: {call['call_id']}")
    index, message, _ = matches[0]
    prefix = messages[:index]
    visible_replies = {m["tool_call_id"]: m["content"] for m in prefix if m["role"] == "tool"}
    previous = next((m for m in reversed(prefix) if m["role"] == "assistant"), {})
    return {
        "case_id": case_id,
        "theory": transcript["artifact"]["theory"],
        **describe_call(call),
        "prior_calls": [
            {**describe_call(earlier), "result": visible_replies[earlier["tool_call_id"]]}
            for earlier in calls
            if earlier["index"] < call["index"] and earlier["tool_call_id"] in visible_replies
        ],
        "current_reasoning": message.get("reasoning"),
        "current_explanation": message.get("content"),
        "preceding_reasoning": previous.get("reasoning"),
        "preceding_explanation": previous.get("content"),
    }


def batches(packets_with_sessions, batch_size):
    batch, size = [], 0
    session_ids = set()
    for packet, session_id in packets_with_sessions:
        chars = len(json.dumps(packet, ensure_ascii=False))
        if batch and (len(batch) == batch_size or size + chars > MAX_BATCH_CHARS or session_id in session_ids):
            yield batch
            batch, size = [], 0
            session_ids.clear()
        batch.append(packet)
        size += chars
        session_ids.add(session_id)
    if batch:
        yield batch


def prepare(data, output, theories, seed, batch_size, results_dir=None):
    if output.exists() or output.is_relative_to(data):
        raise ValueError("choose a new output directory outside the analysis export")
    selected, calls = select_cases(data, theories, seed)
    if not selected:
        raise ValueError("the selected theories have no valid checker calls")
    groups, metadata, packets = defaultdict(list), {}, {}
    for i, (record, call) in enumerate(selected, 1):
        case_id = f"Q{i:05d}"
        metadata[case_id] = record
        groups[record["session_id"]].append((case_id, call))
    for transcript in jsonl_rows(data / "diversity/transcripts.jsonl"):
        sid = transcript["session_id"]
        for case_id, call in groups.pop(sid, []):
            packets[case_id] = make_packet(case_id, transcript, call, calls[sid])
        if not groups:
            break
    if groups:
        raise ValueError(f"missing transcripts for {len(groups)} sessions")

    rubric = RUBRIC.read_bytes()
    output.mkdir(parents=True)
    (output / "rubric.md").write_bytes(rubric)
    batch_hashes = {}
    packets_with_sessions = ((packets[case_id], record["session_id"]) for case_id, record in metadata.items())
    for i, batch in enumerate(batches(packets_with_sessions, batch_size), 1):
        name = f"{i:04d}"
        write_json(output / "batches" / f"{name}.json", batch)
        batch_hashes[name] = digest(batch)
    plan = {"format_version": 1, "cohort": "figure-4c", "seed": seed,
            "max_batch_cases": batch_size, "max_batch_chars": MAX_BATCH_CHARS,
            "export_manifest_sha256": sha256((data / "manifest.json").read_bytes()).hexdigest(),
            "rubric_sha256": sha256(rubric).hexdigest(), "cases": metadata, "batches": batch_hashes}
    if results_dir is not None:
        plan["results_dir"] = str(results_dir)
    write_json(output / "manifest.json", plan)
    print(f"Prepared {len(packets)} cases in {len(batch_hashes)} batches at {output}")


def load_run(root):
    plan = read_json(root / "manifest.json")
    rubric = (root / "rubric.md").read_bytes()
    if sha256(rubric).hexdigest() != plan["rubric_sha256"]:
        raise ValueError("the prepared rubric changed")
    jobs, seen = [], set()
    for name, expected in plan["batches"].items():
        packets = read_json(root / "batches" / f"{name}.json")
        if digest(packets) != expected:
            raise ValueError(f"prepared batch changed: {name}")
        for packet in packets:
            case_id = packet["case_id"]
            if case_id in seen:
                raise ValueError(f"duplicate case in the prepared batches: {case_id}")
            seen.add(case_id)
        jobs.append((name, {p["case_id"]: p for p in packets}))
    if seen != plan["cases"].keys():
        raise ValueError("prepared batches do not cover the manifest cases")
    return plan, rubric.decode("utf-8"), jobs


def saved_reviews(path, packets):
    reviews = {}
    if path.is_file():
        records = read_json(path)
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            raise ValueError(f"expected a judgment or judgment array in {path}")
        for record in records:
            # Hand-written and older reviews are stored as bare judgments.
            wrapped = isinstance(record, dict) and "decision" in record
            review = record["decision"] if wrapped else record
            if not isinstance(review, dict) or not isinstance(review.get("case_id"), str):
                raise ValueError(f"missing or invalid case ID in {path}")
            case_id = review["case_id"]
            if case_id in reviews or case_id not in packets:
                raise ValueError(f"unexpected or duplicate case {case_id} in {path}")
            validate_review(review, packets[case_id])
            reviews[case_id] = {"decision": review,
                                "judge_attempt": record.get("judge_attempt") if wrapped else None}
    return reviews


def response_reviews(text, packets, *, structured):
    accepted, errors = {}, []
    try:
        response = json_response(text)
        if structured:
            if not isinstance(response, dict) or set(response) != {"judgments"}:
                raise ValueError("expected an object containing the judgments array")
            response = response["judgments"]
        elif isinstance(response, dict):
            response = [response]
        if not isinstance(response, list):
            raise ValueError("expected a judgment array")
    except ValueError as exc:
        return accepted, [str(exc)]

    counts = Counter(r.get("case_id") for r in response if isinstance(r, dict)
                     and isinstance(r.get("case_id"), str))
    for review in response:
        case_id = review.get("case_id") if isinstance(review, dict) else None
        if not isinstance(case_id, str) or case_id not in packets or counts[case_id] != 1:
            errors.append("unexpected or duplicate case ID in batch response")
            continue
        try:
            validate_review(review, packets[case_id])
        except ValueError as exc:
            errors.append(f"{case_id}: {exc}")
            continue
        accepted[case_id] = review
    return accepted, errors


def attempt_reviews(root, path, attempt, packets, run_settings):
    case_ids = attempt.get("case_ids")
    if (not isinstance(case_ids, list) or not case_ids
            or any(not isinstance(case_id, str) or case_id not in packets for case_id in case_ids)
            or len(set(case_ids)) != len(case_ids)):
        raise ValueError(f"attempt case IDs differ from the prepared batch: {path}")
    requested = {case_id: packets[case_id] for case_id in case_ids}
    settings = attempt.get("settings")
    structured = settings is not None
    if structured:
        if any(settings.get(key) != value for key, value in run_settings.items()):
            raise ValueError(f"attempt judge settings differ from the saved run: {path}")
        final = path.with_name("final.json")
        if not final.is_file():
            return {}, ["Codex did not write a final response"]
        try:
            text = final.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return {}, ["Codex final response is not UTF-8"]
    else:
        text = attempt.get("stdout")
        if not text:
            return {}, []
        settings = {**run_settings, "codex_version": attempt.get("codex_version")}

    accepted, errors = response_reviews(text, requested, structured=structured)
    source = {"path": path.relative_to(root).as_posix(), "settings": settings, "case_ids": case_ids}
    return {case_id: {"decision": review, "judge_attempt": source}
            for case_id, review in accepted.items()}, errors


def reconcile_reviews(root, name, packets, settings):
    path = root / "reviews" / f"{name}.json"
    saved = saved_reviews(path, packets)
    directory = root / "attempts"
    attempts = [*directory.glob(f"{name}-*.json"), *directory.glob(f"{name}-*/attempt.json")]
    changed = False
    for attempt in sorted(attempts, key=lambda p: (p.stat().st_mtime_ns, p)):
        found, _ = attempt_reviews(root, attempt, read_json(attempt), packets, settings)
        for case_id, entry in found.items():
            previous = saved.get(case_id)
            # Keep the accepted decision and backfill its source on an exact match.
            if previous is None or (previous["judge_attempt"] is None
                                    and previous["decision"] == entry["decision"]):
                saved[case_id] = entry
                changed = True
    if changed:
        write_json(path, list(saved.values()))
    return saved


def batch_metadata(plan, jobs):
    fields = ("cohort", "seed", "max_batch_cases", "max_batch_chars", "export_manifest_sha256", "rubric_sha256")
    return {
        **{field: plan[field] for field in fields if field in plan},
        "case_count": len(plan["cases"]),
        "batch_count": len(jobs),
        "batches": {name: {"case_ids": list(packets), "packet_sha256": plan["batches"][name]}
                    for name, packets in jobs},
    }


def export_results(source, directory, metadata):
    from equational.experiments_utility.study import _lock

    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "batch-metadata.json"
    archive = directory / "judgments.jsonl.gz"
    with _lock(directory / ".results.lock"):
        if metadata_path.exists():
            if read_json(metadata_path) != metadata:
                raise ValueError(f"Results directory contains metadata for another run: {directory}")
        elif archive.exists():
            raise ValueError(f"Results directory already contains judgments: {directory}")
        else:
            write_json(metadata_path, metadata)
        temporary = archive.with_name(archive.name + ".tmp")
        with source.open("rb") as reader, gzip.open(temporary, "wb") as writer:
            shutil.copyfileobj(reader, writer)
        temporary.replace(archive)
    print(f"Exported judgments to {archive}")


def collect(root, plan, jobs):
    settings_path = root / "judge-settings.json"
    settings = read_json(settings_path) if settings_path.is_file() else {}
    rows = []
    for name, packets in jobs:
        for case_id, entry in reconcile_reviews(root, name, packets, settings).items():
            rows.append({**plan["cases"][case_id], "case_id": case_id, "batch": name,
                         "rubric_sha256": plan["rubric_sha256"], "masked_packet": packets[case_id],
                         **entry})
    if len(rows) != len(plan["cases"]):
        raise ValueError(f"Judged {len(rows)} of {len(plan['cases'])} cases. Resume with the same judge settings.")
    output = root / STUDY / "judgments.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in sorted(rows, key=lambda row: row["case_id"]):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(output)
    metadata = batch_metadata(plan, jobs)
    write_json(output.with_name("batch-metadata.json"), metadata)
    if "results_dir" in plan:
        export_results(output, Path(plan["results_dir"]), metadata)
    print(f"Collected {len(rows)} judgments in {output}")


def judge_batch(root, name, packets, saved, rubric, command, env, settings):
    missing = {case_id: p for case_id, p in packets.items() if case_id not in saved}
    prompt = ("Apply the rubric independently to each masked packet using its own evidence. "
              'Return one JSON object with a "judgments" array containing one judgment per case.\n\n'
              + rubric.replace("<<packet>>", json.dumps(list(missing.values()), ensure_ascii=False)))
    attempt_dir = root / "attempts" / f"{name}-{uuid4().hex}"
    path = attempt_dir / "attempt.json"
    attempt = {"case_ids": list(missing), "settings": settings, "status": "running",
               "started_at": datetime.now(timezone.utc).isoformat()}
    # Keep the final message beside its attempt even if review validation is interrupted.
    write_json(path, attempt)
    final = attempt_dir / "final.json"
    errors = []
    with TemporaryDirectory(prefix="equational-query-judge-") as directory:
        schema = Path(directory) / "schema.json"
        write_json(schema, RESPONSE_SCHEMA)
        invocation = [*command, "--output-schema", str(schema), "--output-last-message", str(final), "-"]
        timeout = settings["timeout_seconds"]
        with (attempt_dir / "stdout.txt").open("wb") as stdout, (attempt_dir / "stderr.txt").open("wb") as stderr:
            try:
                result = subprocess.run(invocation, input=prompt, encoding="utf-8", stdout=stdout,
                                        stderr=stderr, cwd=directory, env=env, timeout=timeout)
            except subprocess.TimeoutExpired:
                attempt.update(status="timed_out", returncode=None)
                errors.append(f"Codex timed out after {timeout:g} seconds")
            else:
                attempt.update(status="failed" if result.returncode else "completed", returncode=result.returncode)
                if result.returncode:
                    errors.append(f"Codex exited with status {result.returncode}")
    accepted, response_errors = attempt_reviews(root, path, attempt, missing, {})
    attempt["errors"] = errors + response_errors
    write_json(path, attempt)
    if accepted:
        write_json(root / "reviews" / f"{name}.json", list({**saved, **accepted}.values()))
    return len(accepted), len(missing)


def judge(root, plan, rubric, jobs, model, reasoning, workers, timeout=DEFAULT_TIMEOUT_SECONDS):
    settings_path = root / "judge-settings.json"
    previous_settings = read_json(settings_path) if settings_path.is_file() else {}
    settings = {"model": model, "reasoning": reasoning}
    if previous_settings and previous_settings != settings:
        raise ValueError("resume needs the saved judge model and reasoning setting")
    pending = []
    for name, packets in jobs:
        saved = reconcile_reviews(root, name, packets, previous_settings)
        if len(saved) < len(packets):
            pending.append((name, packets, saved))
    if pending:
        binary = shutil.which("codex")
        if binary is None:
            raise ValueError("install the Codex CLI and sign in with ChatGPT")
        env = {k: v for k, v in os.environ.items()
               if k not in {"CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_ACCESS_TOKEN"}}
        login = subprocess.run([binary, "login", "status"], capture_output=True, text=True,
                               env=env, timeout=timeout)
        if login.returncode or "chatgpt" not in (login.stdout + login.stderr).lower():
            raise ValueError("sign in to the Codex CLI with ChatGPT before judging")
        version = subprocess.check_output([binary, "--version"], text=True, env=env, timeout=timeout).strip()
        write_json(settings_path, settings)
        attempt_settings = {**settings, "codex_version": version, "timeout_seconds": timeout}
        command = [binary, "exec", "--ignore-user-config", "--sandbox", "read-only", "--ephemeral",
                   "--skip-git-repo-check", "-m", model, "-c", 'forced_login_method="chatgpt"',
                   "-c", 'approval_policy="never"', "-c", f"model_reasoning_effort={json.dumps(reasoning)}"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(judge_batch, root, name, packets, saved, rubric, command, env,
                                   attempt_settings): name
                       for name, packets, saved in pending}
            try:
                for future in as_completed(futures):
                    done, total = future.result()
                    print(f"Batch {futures[future]} saved {done}/{total} pending cases", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    collect(root, plan, jobs)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("prepare", help="extract and shuffle masked packets from the export")
    build.add_argument("--data", type=Path, default=DEFAULT_DATA)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--results-dir", type=Path, help="also export completed judgments and batch metadata here")
    build.add_argument("--theory", action="append", default=[], help="theory name, repeat to select several")
    build.add_argument("--seed", type=int, default=20261118)
    build.add_argument("--batch-size", type=int, default=10)
    run = actions.add_parser("judge", help="judge prepared batches with ChatGPT sign-in and resume existing work")
    run.add_argument("--run", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--reasoning", default="medium")
    run.add_argument("--workers", type=int, default=3)
    run.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS,
                     help="maximum seconds per CLI call (default: %(default)s)")
    assemble = actions.add_parser("collect", help="validate and combine completed batch reviews")
    assemble.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            if args.batch_size < 1:
                raise ValueError("batch size must be positive")
            results_dir = args.results_dir.resolve() if args.results_dir else None
            prepare(args.data.resolve(), args.output.resolve(), set(args.theory), args.seed, args.batch_size, results_dir)
            return
        from equational.experiments_utility.study import _lock
        root = args.run.resolve()
        if not (root / "rubric.md").is_file():
            raise ValueError(f"prepare a judging run first: {root}")
        with _lock(root / ".judge.lock"):
            plan, rubric, jobs = load_run(root)
            if args.action == "judge":
                if args.workers < 1:
                    raise ValueError("workers must be positive")
                if not isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
                    raise ValueError("timeout must be a positive finite number of seconds")
                judge(root, plan, rubric, jobs, args.model, args.reasoning, args.workers, args.timeout_seconds)
            else:
                collect(root, plan, jobs)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
