"""Experiments — structural."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from uuid import uuid4
import json
from time import sleep

from equational.evaluation.budgets import audit_receiver_budgets
from equational.evaluation.receiver import evaluate_question
from equational.experiments_utility.analysis import aggregate
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.design import experiment_plan
from equational.experiments_utility.reporting import report_markdown
from equational.exploration.artifacts import write_exploration_artifact
from equational.exploration.compression import compress_guide
from equational.exploration.compress_cutoff import cutoff_guide
from equational.exploration.session import explore
from equational.exploration.truncation import recover_truncated_exploration
from equational.exploration.settings import ExplorationSettings
from equational.inference.openrouter import OpenRouterClient, OpenRouterError
from equational.inference.execution import retryable
from equational.inference.batch import BatchPending, PipelineClient
from equational.inference.usage import usage_record
from equational.persistence import digest, write_json


def run_experiment(exams, *, explorers, receivers, protocol=Protocol(), guides=(), client=None,
                   output, bank_id, progress=None, configuration=None,
                   truncation_policy=None, answer_mode="standard", batch_providers=None,
                   resume=False, watch=False, attach_batches=(), retry_transport_errors=False,
                   service_tiers=None, retry_batch_standard=False, standard_unsubmitted=()):
    plan = experiment_plan(exams, explorers, receivers, protocol, guides)
    if service_tiers:
        plan["service_tiers"] = service_tiers
    if answer_mode not in ("standard", "batch"):
        raise ValueError("answer_mode must be standard or batch")
    if attach_batches and (not resume or answer_mode != "batch"):
        raise ValueError("--attach-batch requires --resume and answer_mode: batch")
    if retry_transport_errors and (not resume or answer_mode != "standard"):
        raise ValueError("--retry-transport-errors requires --resume and answer_mode: standard")
    if retry_batch_standard and (not resume or answer_mode != "batch"):
        raise ValueError("--retry-batch-standard requires --resume and answer_mode: batch")
    if standard_unsubmitted and (not resume or answer_mode != "batch"):
        raise ValueError("Standard recovery of unsubmitted requests requires an existing batch run")
    try:
        import fcntl
    except ImportError:
        fcntl = None
        if resume:
            raise ValueError("--resume requires POSIX file locking") from None
        if answer_mode == "batch" and not watch:
            raise ValueError("Batch runs without resume support require --watch") from None
    if protocol.plots:
        # Resolve optional runtime/import errors before spending on inference.
        from equational.evaluation.completion_curves import write_completion_plots
        import matplotlib
    # Complete validation precedes client creation, file writes, and paid requests.
    root = Path(output)
    fingerprint = digest({"plan": plan, "bank_id": bank_id,
                          "exams": [asdict(e) for e in exams], "answer_mode": answer_mode,
                          "batch_providers": batch_providers or {},
                          "truncation_policy": asdict(truncation_policy) if truncation_policy else None})
    if not resume and root.exists():
        raise ValueError("output directory must be new")
    if resume and not (root / "checkpoint.json").is_file():
        raise ValueError("--resume needs a run with checkpoint.json")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        if fcntl is not None:
            lock = stack.enter_context((root / ".run.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("another process is already advancing this run") from None
        checkpoint_path = root / "checkpoint.json"
        if resume:
            checkpoint = json.loads(checkpoint_path.read_text())
            if checkpoint["fingerprint"] != fingerprint:
                raise ValueError("resume configuration or exam bank differs from the saved run")
            if (root / "run.json").is_file() and (root / "report.md").is_file():
                saved_run = json.loads((root / "run.json").read_text())
                if saved_run["status"] == "completed":
                    report = json.loads((root / "report.json").read_text())
                    if not protocol.plots or (report.get("plots")
                            and all(Path(p).is_file() for p in report["plots"].values())):
                        return report
        else:
            checkpoint = {"fingerprint": fingerprint, "run_id": uuid4().hex,
                          "created_at": datetime.now(timezone.utc).isoformat()}
            write_json(checkpoint_path, checkpoint)
        transport = client or OpenRouterClient.from_env(timeout_seconds=1800)
        pipeline = PipelineClient(transport, root, batch_answers=answer_mode == "batch",
                                  providers=batch_providers, retry_preparation=resume,
                                  retry_transport_errors=retry_transport_errors, service_tiers=service_tiers,
                                  retry_batch_standard=retry_batch_standard,
                                  standard_unsubmitted=standard_unsubmitted)
        for local_id, remote_id in attach_batches:
            pipeline.attach(local_id, remote_id)
        pipeline.refresh()
        while True:
            result = _advance_experiment(exams, explorers=explorers, receivers=receivers,
                protocol=protocol, guides=guides, client=pipeline, output=root, bank_id=bank_id,
                progress=progress, configuration=configuration, truncation_policy=truncation_policy,
                checkpoint=checkpoint, plan=plan)
            if result is not None or not watch:
                return result
            if progress:
                progress("Waiting for remote batches. Keep this process running." if fcntl is None
                         else "Waiting for remote batches. You can stop and rerun with --resume.")
            poll_delay = 60
            while True:
                sleep(poll_delay)
                try:
                    changed = pipeline.refresh()
                except OpenRouterError as exc:
                    if exc.status_code is not None and not retryable(exc.status_code, exc.metadata):
                        raise
                    poll_delay = max(60, exc.retry_after_seconds or 0)
                    if progress:
                        progress(f"Batch status check failed; will retry: {exc}")
                    continue
                poll_delay = 60
                if changed or all(r["state"] == "rejected" or r.get("remote", {}).get("status") in ("completed", "failed", "expired", "cancelled")
                                  for r in pipeline.manifests):
                    break


def _advance_experiment(exams, *, explorers, receivers, protocol, guides, client,
                        output, bank_id, progress, configuration, truncation_policy,
                        checkpoint, plan):
    root = Path(output)
    write_json(root / "plan.json", {**plan, "bank_id": bank_id,
        "answer_mode": "batch" if client.batch_answers else "standard", "batch_providers": client.providers})
    if configuration is not None:
        write_json(root / "config.json", configuration)
    all_guides = [cutoff_guide(g, protocol.guide_max_tokens) for g in guides]
    calls, predictions = list(client.preparation_failures.values()), []
    run_id, created_at = checkpoint["run_id"], checkpoint["created_at"]
    theory_records = [{"id": e.theory.id, "name": e.theory.name,
                       "questions": [{"id": q.candidate.id_for(e.theory), "truth": q.answer}
                                     for q in e.questions]} for e in exams]

    def save_run(status):
        write_json(root / "run.json", {"format_version": 2, "run_id": run_id,
                   "created_at": created_at, "status": status, "bank_id": bank_id, "plan": plan,
                   "theories": theory_records,
                   "answer_mode": "batch" if client.batch_answers else "standard",
                   "batches": client.summary(),
                   "guides": [{"id": g.id, **g.record()} for g in all_guides],
                   "predictions": predictions, "usage": usage_record(calls)})

    if not (root / "run.json").exists():
        save_run("preparing_guides" if explorers else "running")

    def investigate(theory, repetition, model, policy):
        # The assigned condition is fixed by the protocol, including failed trials.
        condition = f"guide-{protocol.compression_tokens}"
        source, outcomes = explore(theory, model, policy,
            ExplorationSettings(checker_quota=0, max_attempts=protocol.max_attempts,
                                mode=protocol.exploration_mode), client,
            repetition=repetition, root=root)
        if source.artifact.finish_reason == "length":
            guide, compression = recover_truncated_exploration(theory, source.artifact,
                outcomes, protocol.compression_tokens, client, root=root,
                policy=truncation_policy, max_attempts=protocol.max_attempts,
                reasoning_context=None if policy.family == "anthropic" else "all_turns")
        elif not source.reusable:
            guide, compression = source, None
        else:
            guide, compression = compress_guide(theory, source.artifact,
                protocol.compression_tokens, client, root=root,
                policy=truncation_policy, max_attempts=protocol.max_attempts)
        guide = cutoff_guide(replace(guide, repetition=repetition, condition=condition),
                             protocol.guide_max_tokens)
        return guide, [*outcomes, *(() if compression is None else (compression,))]

    def answer(exam, index, guide, repetition, receiver):
        return evaluate_question(exam, index, guide, receiver, receivers[receiver],
            client=client, root=root, max_attempts=protocol.max_attempts,
            repetition=repetition)

    for guide in guides:
        if guide.artifact:
            artifact_path = root / "artifacts" / f"{guide.artifact.artifact_id}.json"
            if not artifact_path.exists():
                write_exploration_artifact(artifact_path, guide.artifact)
    guides_ready = sum(g.reusable for g in all_guides)
    total_answers = plan["baseline_calls"] + plan["assisted_calls"]
    # Bound intermediate snapshots while keeping partial scores available to the study summary.
    snapshot_interval = max(10, (total_answers + 9) // 10)
    deferred = False
    with ExitStack() as stack:
        pools = {model: stack.enter_context(ThreadPoolExecutor(max_workers=limit))
                 for model, limit in plan["concurrency_per_model"].items()}
        pending, blocked = set(), []
        failure_status = "failed"

        @stack.push
        def cancel_queued(error_type, error, _traceback):
            if error_type is None:
                return
            # Cancel all queues before any pool waits for its in-flight requests.
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)
            save_run("interrupted" if isinstance(error, KeyboardInterrupt) else failure_status)

        def submit_guide(guide):
            exam = next(e for e in exams if e.theory.id == guide.theory_id)
            for receiver in receivers:
                if protocol.guide_pairing == "all" or guide.author == receiver:
                    for index in range(len(exam.questions)):
                        pending.add(pools[receiver].submit(answer, exam, index, guide, guide.repetition, receiver))

        for model, policy in explorers.items():
            for exam in exams:
                for repetition in range(protocol.repetitions):
                    pending.add(pools[model].submit(investigate, exam.theory, repetition, model, policy))
        # Guide preparation is a prerequisite: no answers or final scores until
        # every assigned exploration has produced a usable document.
        for future in as_completed(pending):
            pending.remove(future)
            if future.cancelled():
                continue
            guide, outcomes = future.result()
            calls.extend(outcomes)
            all_guides.append(guide)
            if guide.reusable:
                guides_ready += 1
            else:
                blocked.append(guide)
                client.preparation_failed(outcomes[-1])
                if len(blocked) == 1:
                    for queued in pending:
                        queued.cancel()
                    save_run("blocked_on_guides")
            if progress:
                progress(f"{guides_ready} guides ready")
        if blocked:
            failure_status = "blocked_on_guides"
            details = ", ".join(f"{g.author}/{g.theory_id}/repetition-{g.repetition}" for g in blocked)
            raise ValueError(f"guide preparation failed: {details}. No answer generation or final report; "
                             "use --resume to retry failed preparation and reuse successful documents.")

        if explorers:
            save_run("running")
        for guide in all_guides:
            submit_guide(guide)
        if protocol.include_baseline:
            jobs = [(e, i, r, m) for m in receivers for e in exams
                    for r in range(protocol.repetitions) for i in range(len(e.questions))]
            Random(protocol.seed).shuffle(jobs)
            for exam, index, repetition, receiver in jobs:
                pending.add(pools[receiver].submit(answer, exam, index, None, repetition, receiver))
        for future in as_completed(pending):
            pending.remove(future)
            try:
                result, outcomes = future.result()
            except BatchPending:
                deferred = True
                continue
            calls.extend(outcomes)
            predictions.append(result)
            answers_done = len(predictions)
            if (not client.batch_answers and answers_done < total_answers
                    and answers_done % snapshot_interval == 0):
                save_run("running")
            if progress and (not client.batch_answers or answers_done % 100 == 0):
                progress(f"{answers_done}/{total_answers} answers; {guides_ready} guides ready")
    if deferred:
        save_run("waiting_for_batches")
        client.submit()
        save_run("waiting_for_batches")
        if progress:
            progress(f"Receiver batches submitted or pending in {root / 'batches'}")
        return None
    unresolved = sum(p["status"] == "unresolved" for p in predictions)
    if unresolved:
        save_run("unresolved")
        raise ValueError(f"{unresolved} answer requests remain unresolved; completed answers and request audits "
                         f"are saved in {root}. No final scores or plots; failed requests require reconciliation.")
    report = aggregate(exams, all_guides, receivers, predictions, seed=protocol.seed,
                       include_baseline=protocol.include_baseline, guide_pairing=protocol.guide_pairing)
    report['compression_policy'] = {'target_tokens': protocol.compression_tokens,
        'guide_max_tokens': protocol.guide_max_tokens,
        'cutoff': 'last sentence or Markdown boundary within the cap; hard token fallback',
        'token_encoding': 'o200k_base',
        'reasoning': truncation_policy.reasoning if truncation_policy else 'low',
        'generation_cap': truncation_policy.max_tokens if truncation_policy else max(4096, 4*protocol.compression_tokens),
        'target_is_soft': True, 'model': 'same explorer'}
    report['compression_policy']['truncation_recovery'] = {
        'method': 'single trace-to-guide call, preserving provider reasoning when possible',
        'guides': [g.source for g in all_guides if g.source.get('recovered_from_truncation')]}
    report['compression_usage'] = usage_record([c for c in calls if c.stage == 'compression'])
    families = {m: p.family for m, p in {**explorers, **receivers}.items()}
    for cell in report["cells"]:
        left, right = families.get(cell["author"]), families.get(cell["receiver"])
        cell["same_family"] = left == right if left is not None and right is not None else None
    report["bank_id"] = bank_id
    report["receiver_budget_audit"] = audit_receiver_budgets(predictions)
    report["usage"] = usage_record(calls)
    report["batches"] = client.summary()
    report["usage_by_stage"] = {stage: usage_record([c for c in calls if c.stage == stage]) for stage in sorted({c.stage for c in calls})}
    report["usage_by_model"] = {model: {
        "exploration": usage_record([c for c in calls if c.model == model and c.stage.startswith("exploration-")]),
        "compression": usage_record([c for c in calls if c.model == model and c.stage == "compression"]),
        "baseline": usage_record([c for c in calls if c.model == model and c.stage == "baseline"]),
        "assisted": usage_record([c for c in calls if c.model == model and c.stage == "assisted"]),
    } for model in sorted({c.model for c in calls})}
    write_json(root / "report.json", report)
    complete = (all(g.reusable for g in all_guides)
                and report["receiver_budget_audit"]["verified"])
    save_run("completed" if complete else "incomplete")
    (root / "report.md").write_text(report_markdown(report), encoding="utf-8")
    if protocol.plots and complete:
        from equational.evaluation.completion_curves import write_completion_plots
        report["plots"] = write_completion_plots([root / "run.json"], output=root / "plots", resume=True)
        write_json(root / "report.json", report)
        with (root / "report.md").open("a", encoding="utf-8") as stream:
            stream.write("\nCompletion curves: [each theory and run](plots/completion-curves-by-theory-and-run.png), "
                         "[equal-theory mean and 95% hierarchical bootstrap intervals](plots/completion-curves-equal-theories-bootstrap-95.png).\n")
    return report
