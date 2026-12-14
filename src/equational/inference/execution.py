"""Inference — execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from random import uniform
from time import perf_counter, sleep
from urllib.parse import quote
from uuid import uuid4

from equational.inference.openrouter import OpenRouterCompletion, OpenRouterError, OpenRouterReasoning, OpenRouterUsage
from equational.inference.records import ModelRequest, RequestKind, OutputBudget, BudgetUnit


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ModelExecutionSettings:
    """A model's shared concurrency allowance, including exploration and retries."""

    max_concurrent_requests: int = 16
    reasoning: OpenRouterReasoning | None = None
    service_tier: str | None = None

    def __post_init__(self):
        _positive_integer(self.max_concurrent_requests, "max_concurrent_requests")
        if self.service_tier not in (None, "default", "flex", "priority", "fast"):
            raise ValueError("invalid service_tier")
        if self.reasoning is not None and not isinstance(self.reasoning, OpenRouterReasoning):
            raise ValueError("reasoning must be OpenRouterReasoning or None")


@dataclass(frozen=True)
class ExecutionSettings:
    """Bounded transport attempts; resume also retries transient server errors."""

    max_attempts: int = 3

    def __post_init__(self):
        _positive_integer(self.max_attempts, "max_attempts")


@dataclass(frozen=True)
class RequestAttempt:
    started_at: str
    elapsed_seconds: float
    completion: OpenRouterCompletion | None
    error: str | None = None
    status_code: int | None = None
    retry_after_seconds: float | None = None
    error_metadata: dict | None = None


@dataclass(frozen=True)
class RequestOutcome:
    session_id: str
    model: str
    stage: str
    question_index: int | None
    request: ModelRequest | None
    status: str  # succeeded, failed, truncated, skipped
    attempts: tuple[RequestAttempt, ...] = ()
    error: str | None = None

    @property
    def completion(self) -> OpenRouterCompletion | None:
        return self.attempts[-1].completion if self.attempts else None


@dataclass(frozen=True)
class RequestJob:
    session_id: str
    model: str
    stage: str
    question_index: int | None
    request: ModelRequest


def execute_request(job, client, config, settings, root, *, resume=False, restart=False,
                    retry_transport_errors=False):
    if hasattr(client, "execute_job"):
        return client.execute_job(job, config, settings, root)
    stem = _stem(root, job) if root is not None else None
    previous = read_outcome(root, job) if resume and not restart else None
    if previous is not None:
        # Never regenerate an answer, including invalid or truncated output.
        if (previous.status != "failed" or any(a.completion for a in previous.attempts)
                or len(previous.attempts) >= settings.max_attempts
                or not _retryable_attempt(previous.attempts[-1], retry_transport_errors)):
            return previous
    attempts = list(previous.attempts) if previous else []
    generation = f".retry-{uuid4().hex}" if restart else ""
    if stem is not None:
        stem.parent.mkdir(parents=True, exist_ok=True)
    for number in range(len(attempts) + 1, settings.max_attempts + 1):
        if attempts:
            # Wait before sending, including after resuming during a retry delay.
            last = attempts[-1]
            elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(last.started_at)).total_seconds()
            remaining = (last.retry_after_seconds or 0) - max(0, elapsed - last.elapsed_seconds)
            delay = min(60.0, 2.0 ** min(number - 2, 6)) + uniform(0, 1)
            sleep(max(delay, remaining))
        started_at, started = _now(), perf_counter()
        completion = error = status_code = retry_after = error_metadata = None
        kwargs = {"model": job.model, "reasoning": config.reasoning}
        if config.service_tier is not None:
            kwargs["service_tier"] = config.service_tier
        if stem is not None:
            raw_path = stem.parent / f"{stem.name}{generation}.attempt-{number:03d}.raw.json"
            _write_json(stem.with_suffix(".json"), {**asdict(job), "status": "running",
                        "started_at": started_at, "raw_response": raw_path.name,
                        "attempts": [asdict(a) for a in attempts]})
            kwargs["on_response"] = lambda payload: _write_json(raw_path, payload)
        try:
            completion = client.complete(job.request, **kwargs)
            if not isinstance(completion, OpenRouterCompletion) or not (
                completion.content.strip() or (job.request.tools and completion.tool_calls)
            ):
                raise ValueError("client must return a nonempty OpenRouterCompletion")
            status = "truncated" if completion.finish_reason == "length" else "succeeded"
            if status == "truncated":
                error = "Provider output limit reached."
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
            if isinstance(exc, OpenRouterError):
                completion, status_code = exc.completion, exc.status_code
                retry_after = exc.retry_after_seconds
                error_metadata = exc.metadata
                if completion is not None and completion.finish_reason == "length":
                    status = "truncated"
        attempt = RequestAttempt(started_at, perf_counter() - started, completion, error,
                                 status_code, retry_after, error_metadata)
        attempts.append(attempt)
        outcome = RequestOutcome(job.session_id, job.model, job.stage, job.question_index,
                                 job.request, status, tuple(attempts), error)
        _save_outcome(root, outcome)
        # Never repeat generated output; it would spend the same trial's budget again.
        may_retry = retryable(status_code, error_metadata) if resume or status_code == 402 else status_code == 429
        if retry_transport_errors:
            may_retry = _retryable_attempt(attempt, True)
        if not may_retry or completion is not None or number == settings.max_attempts:
            return outcome


def _now():
    return datetime.now(timezone.utc).isoformat()


def retryable(status_code, error_metadata=None):
    return (status_code in (408, 429, 500, 502, 503, 504)
            or (status_code == 402 and isinstance(error_metadata, dict)
                and error_metadata.get("limit_source") == "openrouter_in_flight_budget"))


def _retryable_attempt(attempt, retry_transport_errors):
    """Opt-in retries lost responses, preserving failed attempts and unknown usage."""
    return (retryable(attempt.status_code, attempt.error_metadata)
            or (retry_transport_errors and attempt.status_code is None
                and attempt.completion is None and (attempt.error or "").startswith((
                    "IncompleteRead:", "RemoteDisconnected:",
                    "OpenRouterError: OpenRouter request failed:",
                    "OpenRouterError: OpenRouter returned a non-JSON response"))))


def outcome_from_record(record):
    """Restore an audit or an archived guide-preparation failure."""
    request = dict(record["request"])
    request["kind"] = RequestKind(request["kind"])
    if request.get("output_budget") is not None:
        budget = request["output_budget"]
        request["output_budget"] = OutputBudget(budget["limit"], BudgetUnit(budget["unit"]))
    if request.get("messages") is not None:
        request["messages"] = tuple(request["messages"])
    request["tools"] = tuple(request.get("tools", ()))
    request = ModelRequest(**request)
    attempts = []
    for item in record["attempts"]:
        item = dict(item)
        completion = item.pop("completion")
        if completion is not None:
            completion = dict(completion)
            completion.pop("request", None)
            completion.setdefault("requested_model", record["model"])
            completion["usage"] = OpenRouterUsage(**completion["usage"])
            if completion.get("assistant_message") is not None:
                completion["assistant_message"].setdefault("content", completion["content"])
            completion = OpenRouterCompletion(request=request, **completion)
        attempts.append(RequestAttempt(completion=completion, **item))
    return RequestOutcome(record["session_id"], record["model"], record["stage"], record["question_index"],
                          request, record["status"], tuple(attempts), record.get("error"))


def read_outcome(root, job):
    """Replay a durable response using the caller's validated, identical request."""
    if root is None:
        return None
    path = _stem(root, job).with_suffix(".json")
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    from equational.persistence import digest
    if digest(record["request"]) != digest(asdict(job.request)):
        raise ValueError(f"saved request differs from current request: {path}")
    attempts = list(outcome_from_record(record).attempts)
    interrupted = record["status"] == "running"
    if interrupted:
        # A raw response can survive a crash before the parsed outcome is saved.
        from equational.inference.openrouter import _completion_from_payload
        raw = path.parent / record.get("raw_response", f"{path.stem}.attempt-{len(attempts) + 1:03d}.raw.json")
        if not raw.exists():
            raise ValueError(f"interrupted standard request has no recorded response: {path}; "
                             "reconcile it before retrying to avoid duplicate spend")
        payload = json.loads(raw.read_text())
        try:
            completion = _completion_from_payload(job.request, job.model, payload)
            error, code, error_metadata = None, None, None
            record["status"] = "truncated" if completion.finish_reason == "length" else "succeeded"
        except OpenRouterError as exc:
            completion, error, code = exc.completion, str(exc), exc.status_code
            error_metadata = exc.metadata
            record["status"] = "truncated" if completion and completion.finish_reason == "length" else "failed"
        attempts.append(RequestAttempt(record["started_at"], 0, completion, error, code,
                                       error_metadata=error_metadata))
        record["error"] = error
    result = RequestOutcome(job.session_id, job.model, job.stage, job.question_index,
                            job.request, record["status"], tuple(attempts), record.get("error"))
    if interrupted:
        _save_outcome(root, result)
    return result


def response_directory(model, session_id):
    """Relative directory shared by a session's transcript and request audit."""
    parts = [quote(part, safe="") for part in (model, session_id)]
    parts = [part.replace(".", "%2E") if part in (".", "..") else part for part in parts]
    return Path("responses", *parts)


def _exam_directory(kind, model, session_id):
    parts = [quote(part, safe="") for part in (model, session_id)]
    parts = [part.replace(".", "%2E") if part in (".", "..") else part for part in parts]
    return Path("exams", kind, *parts)


def _is_exam_request(result):
    return result.stage in ("baseline", "assisted")


def _stem(root, result):
    name = result.stage if result.question_index is None else f"{result.stage}-{result.question_index + 1:03d}"
    if _is_exam_request(result):
        return root / _exam_directory("audit", result.model, result.session_id) / name
    return root / response_directory(result.model, result.session_id) / "audit" / name


def _write_json(path, record):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_outcome(root, result):
    if root is None:
        return
    stem = _stem(root, result)
    stem.parent.mkdir(parents=True, exist_ok=True)
    record = asdict(result)
    # The outcome already stores the request once at top level. Dataclass
    # expansion otherwise repeats it inside every completion, which is
    # especially large for compression prompts containing the source notes.
    for attempt in record["attempts"]:
        completion = attempt.get("completion")
        if completion is not None:
            completion.pop("request", None)
            if completion.get("requested_model") == record["model"]:
                completion.pop("requested_model")
            message = completion.get("assistant_message")
            if isinstance(message, dict) and message.get("content") == completion.get("content"):
                message.pop("content")
    audit_path = stem.with_suffix(".json")
    _write_json(audit_path, record)
    if _is_exam_request(result):
        from equational.exploration.transcript import render_request
        markdown_path = (root / _exam_directory("responses", result.model, result.session_id)
                         / f"{stem.name}.md")
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_request(record, audit_path), encoding="utf-8")


def normal_completion(outcome):
    return (outcome.status == "succeeded" and outcome.completion is not None
            and outcome.completion.finish_reason == "stop" and not outcome.completion.tool_calls)
