"""Durable receiver batches and opt-in batches of independent exploration turns."""

import json
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from time import time
from uuid import uuid4

from equational.persistence import digest, write_json
from .execution import (RequestAttempt, RequestOutcome, _now, _save_outcome,
                        execute_request, retryable, read_outcome, outcome_from_record)
from .openrouter import OpenRouterError, _completion_from_payload, _error_metadata, request_payload


class BatchPending(Exception):
    """This question is queued or awaiting a remote batch result."""


TERMINAL = {"completed", "failed", "expired", "cancelled"}


class PipelineClient:
    """Replay saved standard calls and enqueue independent receiver questions."""

    def __init__(self, standard, root, *, batch_answers=False, providers=None, retry_preparation=False,
                 retry_transport_errors=False, service_tiers=None, retry_batch_standard=False,
                 batch_exploration=False, standard_unsubmitted=()):
        self.standard, self.root = standard, Path(root)
        self.batch_answers = batch_answers
        self.batch_exploration = batch_exploration
        self.retry_batch_standard = retry_batch_standard
        self.providers = providers or {}
        self.directory = self.root / "batches"
        self.queued, self.history = {}, defaultdict(list)
        self.manifests = []
        self.lock = Lock()
        self.standard_unsubmitted = set(standard_unsubmitted)
        self.routing_path = self.root / "standard-unsubmitted-routing.json"
        self.standard_routes = json.loads(self.routing_path.read_text()) if self.routing_path.exists() else {}
        self.retry_preparation = retry_preparation
        self.retry_transport_errors = retry_transport_errors
        self.service_tiers = service_tiers or {}
        self.preparation_failures = {path.stem: outcome_from_record(json.loads(path.read_text()))
                                    for path in (self.root / "preparation-failures").glob("*.json")}

    def preparation_failed(self, outcome):
        """Archive the failed stage before a later --resume may replace its audit."""
        record = asdict(outcome)
        key = digest(record)
        write_json(self.root / "preparation-failures" / f"{key}.json", record)
        self.preparation_failures[key] = outcome

    def refresh(self):
        changed = False
        self.history.clear()
        self.manifests = []
        for path in sorted(self.directory.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["state"] == "submitting":
                raise ValueError(f"batch submission outcome is unknown: {path}; check OpenRouter logs, "
                                 f"then resume with --attach-batch {path.stem}=REMOTE_BATCH_ID")
            if record["state"] == "submitted" and record["remote"]["status"] not in TERMINAL:
                remote = self.standard.batch("GET", record["remote"]["id"])
                if remote.get("id") != record["remote"]["id"] or "status" not in remote:
                    raise ValueError("batch retrieval returned an invalid ID or status")
                record["remote"] = remote
                write_json(path, record)
                changed |= remote["status"] in TERMINAL
            self.manifests.append(record)
            remote = record.get("remote", {})
            results = remote.get("results") or []
            by_id = {r["custom_id"]: r for r in results}
            expected = {r["custom_id"] for r in record["requests"]}
            if len(by_id) != len(results) or set(by_id) - expected:
                raise ValueError(f"unexpected or duplicate batch result IDs: {path}")
            if remote.get("status") == "completed" and set(by_id) != expected:
                raise ValueError(f"completed batch is missing results: {path}")
            for request in record["requests"]:
                self.history[request["custom_id"]].append((record, request, by_id.get(request["custom_id"])))
        for entries in self.history.values():
            entries.sort(key=lambda entry: entry[0]["submitted_at"])
        return changed

    def attach(self, local_id, remote_id):
        """Recover an acknowledged remote job after its submission response was lost."""
        if not local_id.isalnum():
            raise ValueError("invalid local batch ID")
        path = self.directory / f"{local_id}.json"
        record = json.loads(path.read_text())
        if record["state"] != "submitting":
            raise ValueError("only an uncertain submission can be attached")
        remote = self.standard.batch("GET", remote_id)
        if (remote.get("id") != remote_id or remote.get("model") != record["model"]
                or remote.get("request_counts", {}).get("total") != len(record["requests"])):
            raise ValueError("remote batch does not match the saved submission")
        expected = {r["custom_id"] for r in record["requests"]}
        if remote.get("results") is not None and {r["custom_id"] for r in remote["results"]} != expected:
            raise ValueError("remote batch request IDs differ from the saved submission")
        record.update(state="submitted", remote=remote)
        write_json(path, record)

    def execute_job(self, job, config, settings, root):
        if job.model in self.service_tiers:
            config = replace(config, service_tier=self.service_tiers[job.model])
        batched = ((self.batch_answers and job.stage in ("baseline", "assisted"))
                   or (self.batch_exploration and job.stage.startswith("exploration-")))
        if not batched:
            previous = (read_outcome(root, job) if self.retry_preparation
                        and (job.stage.startswith("exploration-") or job.stage == "compression") else None)
            restart = previous is not None and digest(asdict(previous)) in self.preparation_failures
            return execute_request(job, self.standard, config, settings, root, resume=True, restart=restart,
                                   retry_transport_errors=self.retry_transport_errors)
        body = request_payload(job.request, job.model, config.reasoning, service_tier=config.service_tier)
        # Stable logical identity keeps repetitions distinct even with identical prompts.
        key = digest((job.model, job.session_id, job.stage, job.question_index))
        if self.standard_unsubmitted and key not in self.standard_unsubmitted and key not in self.standard_routes:
            # This recovery pass advances only its explicit selection, even if an
            # accepted batch has since expired or failed and might otherwise retry.
            raise BatchPending()
        if key in self.standard_unsubmitted or key in self.standard_routes:
            # Only explicitly selected requests with no accepted or uncertain batch
            # may switch routes. Persist the choice before sending, so every future
            # resume reuses standard answers rather than submitting them as batches.
            for record, saved, _ in self.history.get(key, ()):
                if (record.get("state") != "rejected" or record.get("remote")
                        or record.get("status_code") not in (402, 429)):
                    raise ValueError("Cannot route an accepted or uncertain batch request to standard")
                if digest(saved["body"]) != digest(body):
                    raise ValueError("Saved batch request differs from standard recovery")
            with self.lock:
                if key in self.standard_routes and self.standard_routes[key] != digest(body):
                    raise ValueError("Standard recovery request changed")
                if key not in self.standard_routes:
                    self.standard_routes[key] = digest(body)
                    write_json(self.routing_path, self.standard_routes)
            recovered = execute_request(job, self.standard, config, settings,
                                        Path(root) / "standard-retries", resume=True)
            _save_outcome(root, recovered)
            return recovered
        attempts, status, error = [], None, None
        provider_failure = False
        for record, saved, result in self.history.get(key, ()):
            provider_failure = False
            if digest(saved["body"]) != digest(body):
                raise ValueError("saved batch request differs from current request")
            remote = record.get("remote", {})
            if record["state"] == "submitted" and remote.get("status") not in TERMINAL:
                raise BatchPending()
            completion = code = error = error_metadata = retry_after = None
            try:
                if result is None:
                    code = record.get("status_code")
                    error_metadata = record.get("error_metadata")
                    detail = remote.get("error")
                    if (isinstance(detail, dict) and remote.get("request_counts", {}).get("completed") == 0
                            and str(detail.get("code")).isdigit()):
                        code = int(detail["code"])
                        error_metadata = _error_metadata(detail)
                    if (remote.get("status") == "expired"
                            and remote.get("request_counts", {}).get("completed") == 0):
                        code = 408
                    raise OpenRouterError(str(remote.get("error") or record.get("error")
                                              or f"Batch {remote.get('status')} without results"), status_code=code,
                                          metadata=error_metadata,
                                          retry_after_seconds=record.get("retry_after_seconds"))
                response = result.get("response")
                if response is None:
                    detail = result.get("error") or {}
                    provider_failure = isinstance(detail, dict) and detail.get("type") == "provider_error"
                    code = detail.get("code") if isinstance(detail, dict) else None
                    code = int(code) if str(code).isdigit() else None
                    raise OpenRouterError(str(detail), status_code=code, metadata=_error_metadata(detail))
                code = response.get("status_code", 200)
                payload = response.get("body") or {}
                if code >= 400 and not payload.get("choices"):
                    raise OpenRouterError(str(payload), status_code=code, metadata=_error_metadata(payload.get("error")))
                completion = _completion_from_payload(job.request, job.model, payload)
                status = "truncated" if completion.finish_reason == "length" else "succeeded"
                error = "Provider output limit reached." if status == "truncated" else None
                code = None
            except OpenRouterError as exc:
                completion, code, error = exc.completion, exc.status_code, str(exc)
                error_metadata, retry_after = exc.metadata, exc.retry_after_seconds
                status = "truncated" if completion and completion.finish_reason == "length" else "failed"
            attempts.append(RequestAttempt(record["submitted_at"], 0, completion, error, code,
                                           retry_after, error_metadata))
        if attempts:
            outcome = RequestOutcome(job.session_id, job.model, job.stage, job.question_index,
                                     job.request, status, tuple(attempts), error)
            retry_root = Path(root) / "standard-retries"
            previous_retry = read_outcome(retry_root, job)
            if previous_retry is not None or (
                    self.retry_batch_standard and status == "failed"
                    and not any(a.completion for a in attempts)
                    and (provider_failure or retryable(attempts[-1].status_code,
                                                       attempts[-1].error_metadata))):
                # Keep the original batch and separate standard audits. Replays
                # include both histories without generating another scored answer.
                recovered = (execute_request(job, self.standard, config, settings, retry_root,
                                             resume=True, retry_transport_errors=True)
                             if self.retry_batch_standard else previous_retry)
                outcome = replace(recovered, attempts=tuple(attempts) + recovered.attempts)
                _save_outcome(root, outcome)
                return outcome
            _save_outcome(root, outcome)
            if (status != "failed" or any(a.completion for a in attempts)
                    or len(attempts) >= settings.max_attempts
                    or not retryable(attempts[-1].status_code, attempts[-1].error_metadata)):
                return outcome
            if self.history[key][-1][0].get("retry_at", 0) > time():
                raise BatchPending()
        with self.lock:
            self.queued[key] = (job, {"custom_id": key, "body": body})
        raise BatchPending()

    def submit(self):
        if self.standard_unsubmitted and self.queued:
            raise ValueError("Standard-only recovery will not submit or retry remote batches")
        by_exam = defaultdict(list)
        for job, request in self.queued.values():
            # Independent explorations can share a batch for their next turn.
            session = "explorations" if self.batch_exploration and job.stage.startswith("exploration-") else job.session_id
            order = request["custom_id"] if session == "explorations" else job.question_index
            by_exam[job.model, session, job.stage].append((order, request))
        for (model, session_id, stage), entries in sorted(by_exam.items()):
            # Receiver batches preserve their theory/condition/repetition boundary.
            # Exploration batches combine independent sessions at the same turn.
            # Retries include only unresolved requests, with stable custom IDs.
            requests = [request for _, request in sorted(entries, key=lambda entry: entry[0])]
            record = {"state": "submitting", "submitted_at": _now(), "model": model,
                      "session_id": session_id, "stage": stage, "requests": requests}
            path = self.directory / f"{uuid4().hex}.json"
            write_json(path, record)  # Write intent before making a paid request.
            payload = {"endpoint": "/v1/chat/completions", "model": model}
            if model in self.providers:
                payload["provider"] = {"only": [self.providers[model]]}
            payload["requests"] = requests  # OpenRouter requires requests last.
            try:
                remote = self.standard.batch("POST", payload=payload)
                if not isinstance(remote.get("id"), str) or "status" not in remote:
                    raise OpenRouterError("batch submission returned no ID or status")
            except OpenRouterError as exc:
                # A timeout/5xx could have accepted the batch. Never blindly POST it again.
                if exc.status_code is not None and 400 <= exc.status_code < 500:
                    record.update(state="rejected", status_code=exc.status_code, error=str(exc),
                                  error_metadata=exc.metadata, retry_after_seconds=exc.retry_after_seconds,
                                  retry_at=time() + (exc.retry_after_seconds or 0))
                    write_json(path, record)
                    if exc.status_code == 429 or (exc.status_code == 402 and retryable(402, exc.metadata)):
                        self.manifests.append(record)
                        continue
                raise
            record.update(state="submitted", remote=remote)
            write_json(path, record)
            self.manifests.append(record)
        self.queued.clear()

    def summary(self):
        return [{"id": r.get("remote", {}).get("id"), "model": r["model"],
                 "session_id": r.get("session_id"), "stage": r.get("stage"),
                 "status": r.get("remote", {}).get("status", r["state"]),
                 "usage": r.get("remote", {}).get("usage"),
                 "request_counts": r.get("remote", {}).get("request_counts")}
                for r in self.manifests]
