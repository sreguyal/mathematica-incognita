"""Exploration — session."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from equational.certification.certifier import CertificationSettings
from equational.exploration.artifacts import ExplorationArtifact, write_exploration_artifact
from equational.exploration.checker import CheckerSession
from equational.exploration.guides import Guide
from equational.exploration.prompts import exploration_prompt
from equational.exploration.settings import ExplorationSettings
from equational.exploration.transcript import render as render_conversation
from equational.inference.execution import (
    ExecutionSettings,
    RequestJob,
    execute_request,
    normal_completion,
    response_directory,
)
from equational.inference.records import BudgetUnit, ModelRequest, OutputBudget, RequestKind
from equational.persistence import write_json


def explore(theory, model, policy, settings: ExplorationSettings, client, *, repetition=0, root=None, certification=CertificationSettings(), checker=None):
    """The explorer chooses each check and when to finish; no exam enters chat."""
    session = f"{theory.id}-exploration-{repetition}"
    if checker is not None:
        if checker.theory != theory or checker.quota != settings.checker_quota or checker.used:
            raise ValueError("supplied checker must be fresh and match the exploration")
    else:
        checker = CheckerSession(theory, settings.checker_quota, certification) if settings.checker_quota else None
    prompt = exploration_prompt(theory, settings, certification)
    messages, calls, checks = [{"role": "user", "content": prompt}], [], []
    session_path = response_directory(model, session)
    transcript_path = session_path / "audit" / "conversation.json"
    final, error = None, None
    remaining_tokens = policy.max_tokens

    def save(status):
        if root is not None:
            record = {
                "theory_id": theory.id, "model": model, "repetition": repetition, "status": status,
                "checker_quota": settings.checker_quota, "checks_used": checker.used if checker else 0,
                "output_token_budget": policy.max_tokens, "output_tokens_remaining": remaining_tokens,
                "messages": messages, "checks": checks, "error": error,
            }
            path = Path(root) / transcript_path
            write_json(path, record)
            if status != "running":
                (Path(root) / session_path / "conversation.md").write_text(render_conversation(record, path), encoding="utf-8")

    # Every continuation consumes at least one check; one last completion writes
    # the guide. No extra prose/format-repair calls can extend this bound.
    for number in range(1, settings.checker_quota+2):
        request = ModelRequest(RequestKind.CHEATSHEET, prompt, OutputBudget(remaining_tokens, BudgetUnit.TOKENS),
                               messages=tuple(deepcopy(messages)), tools=checker.tools if checker else (),
                               tool_choice=("auto" if checker.remaining else "none") if checker else None)
        outcome = execute_request(RequestJob(session, model, f"exploration-{number:03d}", None, request), client, policy.execution,
                           ExecutionSettings(max_attempts=settings.max_attempts), root)
        calls.append(outcome)
        # Completion tokens include reasoning and tool arguments. Input history
        # is not part of this output budget; reasoning must not be charged twice.
        used = [a.completion.usage.completion_tokens for a in outcome.attempts if a.completion is not None]
        remaining_tokens = remaining_tokens - sum(used) if all(n is not None for n in used) else None
        completion = outcome.completion
        if completion is not None:
            messages.append(deepcopy(completion.assistant_message) or {"role": "assistant", "content": completion.content})
        if outcome.status != "succeeded" or completion is None or completion.finish_reason not in ("stop", "tool_calls"):
            error = outcome.error or "Exploration did not finish normally."
            break
        if remaining_tokens is not None and remaining_tokens < 0:
            error = "Provider exceeded the exploration output token budget."
            break
        if not completion.tool_calls:
            if normal_completion(outcome):
                final = outcome
            else:
                error = "Provider reported tool calls but supplied none."
            break
        if remaining_tokens is None:
            error = "Provider omitted completion token usage; cannot budget an exploration continuation."
            break
        if remaining_tokens == 0:
            error = "Exploration output token budget exhausted before a final guide."
            break
        if checker is None or not checker.remaining:
            error = "Provider requested tools after the quota was exhausted."
            break
        ids = [call["id"] for call in completion.tool_calls]
        if len(set(ids)) != len(ids):
            error = "Provider returned duplicate tool call IDs in one response."
            break
        # Request sequential calls, but safely handle providers returning several:
        # each has its own quota charge/result; excess calls never reach a solver.
        for call in completion.tool_calls:
            started = perf_counter()
            result = checker.call(call["function"]["name"], call["function"]["arguments"])
            checks.append({"tool_call": call, "response": result, "result": checker.last_result,
                           "elapsed_seconds": getattr(checker, "last_elapsed_seconds", perf_counter()-started)})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        save("running")
    notes = final.completion.content if final is not None else ""
    reusable = final is not None and bool(notes.strip())
    if not reusable and error is None:
        error = "Exploration did not produce a nonempty final guide."
    save("succeeded" if reusable else "failed")
    last = calls[-1].completion
    artifact = ExplorationArtifact(
        notes=notes, theory=theory.text, objective="structural_exploration", prompt=prompt,
        model=model, settings={"policy": asdict(policy), "settings": asdict(settings), "certification": asdict(certification)},
        origin={"theory_id": theory.id, "repetition": repetition, "session_id": session,
                "started_at": calls[0].attempts[0].started_at,
                "run_directory": str(Path(root).resolve()) if root is not None else None,
                "transcript": str(transcript_path) if root is not None else None,
                "checker_quota": settings.checker_quota, "checks_used": checker.used if checker else 0,
                "output_token_budget": policy.max_tokens, "output_tokens_remaining": remaining_tokens,
                "checker_statuses": dict(Counter(c["result"]["status"] for c in checks)),
                "checker_seconds": sum(c["elapsed_seconds"] for c in checks),
                "generation_id": last.generation_id if last else None,
                "provider": last.provider if last else None,
                "resolved_model": last.model if last else None, "error": error},
        status="succeeded" if reusable else "failed", finish_reason=last.finish_reason if last else None,
        usage=tuple(asdict(a.completion.usage) if a.completion else None for call in calls for a in call.attempts))
    if root is not None:
        artifact_path = Path(root) / "artifacts" / f"{artifact.artifact_id}.json"
        if not artifact_path.exists():
            write_exploration_artifact(artifact_path, artifact)
    return Guide(model, theory.id, repetition, notes, artifact=artifact, status=artifact.status), calls
