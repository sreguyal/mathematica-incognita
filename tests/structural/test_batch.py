"""Batch lifecycle and restart tests: no paid API calls."""

import json
from http.client import IncompleteRead
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from equational.experiments_utility.config import Protocol
from equational.experiments_utility.structural import run_experiment
from equational.inference.openrouter import OpenRouterClient, OpenRouterError
from equational.inference.execution import ExecutionSettings, RequestJob, execute_request
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind, ModelRequest, OutputBudget, BudgetUnit
from equational.persistence import digest
from tests.inference.test_budget_retry import IN_FLIGHT
from tests.structural.test_structural import FakeClient, fixture


class BatchService(FakeClient):
    def __init__(self, exam, **kwargs):
        super().__init__((exam,), check_count=0, **kwargs)
        self.submissions, self.remote = [], {}
        self.lost_submission = False

    def batch(self, method, batch_id=None, payload=None):
        if method == "GET":
            return self.remote[batch_id]
        self.submissions.append(payload)
        batch_id = f"batch-{len(self.submissions)}"
        result = {"id": batch_id, "model": payload["model"], "status": "in_progress",
                  "request_counts": {"total": len(payload["requests"]), "completed": 0, "failed": 0},
                  "results": None, "usage": None}
        self.remote[batch_id] = result
        if self.lost_submission:
            raise OpenRouterError("connection lost after submission")
        return result

    def finish(self, batch_id, *, failures=None):
        failures = failures or {}
        batch = self.remote[batch_id]
        submission = self.submissions[int(batch_id.split("-")[-1]) - 1]
        results = []
        for index, entry in enumerate(submission["requests"]):
            fault = failures.get(index)
            if fault == "retry":
                results.append({"custom_id": entry["custom_id"], "error": {"code": 429}})
                continue
            content = "not JSON" if fault == "invalid" else '{"answer":"follows"}'
            results.append({"custom_id": entry["custom_id"], "response": {"status_code": 200,
                "body": {"id": f"{batch_id}-{index}", "model": submission["model"], "provider": "mock",
                         "choices": [{"finish_reason": "length" if fault == "truncated" else "stop",
                                      "message": {"role": "assistant", "content": content}}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                   "total_tokens": 15, "cost": .005}}}})
        self.remote[batch_id] = {**batch, "status": "completed", "results": list(reversed(results)),
                                "usage": {"cost": .005 * len(results)}}

    def finish_all(self, *, failures=None):
        for batch_id, batch in list(self.remote.items()):
            if batch["status"] == "in_progress":
                self.finish(batch_id, failures=(failures or {}).get(batch_id))


class BatchTests(unittest.TestCase):
    def test_standard_retry_does_not_duplicate_pending_batches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            service = BatchService(fixture())
            self.run_pipeline(root, service)
            calls, batches = len(service.calls), len(service.submissions)
            self.run_pipeline(root, service, resume=True, retry_batch_standard=True)
            self.assertEqual(len(service.calls), calls)
            self.assertEqual(len(service.submissions), batches)

    def test_failed_batch_standard_retry_preserves_other_answers_and_replays(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            service = BatchService(fixture())
            self.run_pipeline(root, service)
            service.finish_all(failures={"batch-1": {1: "invalid", 2: "truncated"}})
            result = service.remote["batch-1"]["results"][-1]
            result.pop("response")
            result["error"] = {"type": "provider_error", "message": "inference error"}
            before, batches = len(service.calls), len(service.submissions)
            self.run_pipeline(root, service, resume=True, retry_batch_standard=True)
            self.assertEqual(len(service.calls), before + 1)
            self.assertEqual(len(service.submissions), batches)
            data = json.loads((root / "run.json").read_text())
            self.assertEqual(data["status"], "completed")
            self.assertEqual(sum(p["status"] == "invalid" for p in data["predictions"]), 1)
            self.assertEqual(sum(p["status"] == "truncated" for p in data["predictions"]), 1)
            (root / "report.md").unlink()
            self.run_pipeline(root, service, resume=True)
            self.assertEqual(len(service.calls), before + 1)
            self.assertEqual(len(service.submissions), batches)
            audits = list((root / "standard-retries").rglob("*.json"))
            self.assertTrue(audits)

    def test_service_tier_applies_to_preparation_and_answers_and_is_fixed_on_resume(self):
        tiers = []

        class TierService(BatchService):
            def complete(self, request, *, service_tier=None, **kwargs):
                tiers.append((request.kind, service_tier))
                return super().complete(request, **kwargs)

        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            service = TierService(fixture())
            self.run_pipeline(root, service, answer_mode="standard", service_tiers={"model": "flex"})
            self.assertTrue(tiers)
            self.assertTrue(all(tier == "flex" for _, tier in tiers))
            self.assertIn(RequestKind.BASELINE_ANSWER, {kind for kind, _ in tiers})
            before = len(tiers)
            self.run_pipeline(root, service, answer_mode="standard", service_tiers={"model": "flex"}, resume=True)
            self.assertEqual(len(tiers), before)
            with self.assertRaisesRegex(ValueError, "configuration.*differs"):
                self.run_pipeline(root, service, answer_mode="standard", resume=True)

    def run_pipeline(self, root, service, **kwargs):
        args = dict(explorers={"model": ModelPolicy()}, receivers={"model": ModelPolicy()},
                    protocol=Protocol(plots=False, repetitions=2), client=service, output=root,
                    bank_id="bank", answer_mode="batch", batch_providers={"model": "mock"})
        args.update(kwargs)
        return run_experiment((fixture(),), **args)

    def test_fresh_runs_without_fcntl(self):
        service = BatchService(fixture())
        with TemporaryDirectory() as directory, patch.dict("sys.modules", {"fcntl": None}), \
                patch("equational.experiments_utility.structural.sleep", side_effect=lambda _: service.finish_all()):
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "--resume requires POSIX file locking"):
                self.run_pipeline(root / "batch", service, resume=True)
            with self.assertRaisesRegex(ValueError, "require --watch"):
                self.run_pipeline(root / "batch", service)
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(service.calls, [])
            self.assertEqual(service.submissions, [])

            standard = self.run_pipeline(root / "standard", service, answer_mode="standard")
            watched = self.run_pipeline(root / "batch", service, watch=True)
            self.assertEqual(standard["statuses"], {"valid": 24})
            self.assertEqual(watched["statuses"], {"valid": 24})
            self.assertFalse(list(root.glob("*/.run.lock")))

    def test_explicit_standard_transport_retry_reuses_all_other_answers_and_guides(self):
        class DroppedResponse(BatchService):
            dropped = False

            def complete(self, request, **kwargs):
                if request.kind is RequestKind.BASELINE_ANSWER and not self.dropped:
                    self.dropped = True
                    raise IncompleteRead(b"partial response")
                return super().complete(request, **kwargs)

        service = DroppedResponse(fixture())
        with TemporaryDirectory() as directory, patch("equational.inference.execution.sleep"):
            root = Path(directory) / "run"
            with self.assertRaisesRegex(ValueError, "1 answer requests remain unresolved"):
                self.run_pipeline(root, service, answer_mode="standard")
            before = json.loads((root / "run.json").read_text())
            calls_before = len(service.calls)
            with self.assertRaisesRegex(ValueError, "1 answer requests remain unresolved"):
                self.run_pipeline(root, service, answer_mode="standard", resume=True)
            self.assertEqual(len(service.calls), calls_before)
            report = self.run_pipeline(root, service, answer_mode="standard", resume=True,
                                       retry_transport_errors=True)
            after = json.loads((root / "run.json").read_text())
            self.assertEqual(len(service.calls), calls_before + 1)
            self.assertEqual(after["status"], "completed")
            self.assertEqual({g["id"]: g for g in after["guides"]},
                             {g["id"]: g for g in before["guides"]})
            key = lambda row: (row["question_id"], row["guide_id"], row["repetition"])
            original = {key(p): p for p in before["predictions"] if p["correct"] is not None}
            recovered = {key(p): p for p in after["predictions"]}
            self.assertTrue(all(recovered[k] == p for k, p in original.items()))
            self.assertEqual(report["usage"]["attempts"], before["usage"]["attempts"] + 1)
            self.assertEqual(report["usage"]["cost"]["missing"], 1)

    def test_standard_exploration_batched_independent_answers_and_resume(self):
        service = BatchService(fixture())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            self.assertIsNone(self.run_pipeline(root, service))
            self.assertEqual(len(service.calls), 2)
            self.assertTrue(all(r.kind is RequestKind.CHEATSHEET for _, r, _ in service.calls))
            self.assertEqual(len(service.submissions), 4)
            for payload in service.submissions:
                self.assertEqual(payload["provider"], {"only": ["mock"]})
                self.assertEqual(len(payload["requests"]), 6)
            entries = [entry for payload in service.submissions for entry in payload["requests"]]
            self.assertEqual(len(entries), 24)
            self.assertEqual(len({r["custom_id"] for r in entries}), 24)
            for entry in entries:
                body = entry["body"]
                self.assertEqual(body["max_completion_tokens"], 10000)
                self.assertEqual(body["reasoning"]["effort"], "medium")
                self.assertEqual(len(body["messages"]), 1)
                self.assertEqual(body["messages"][0]["content"].count("\n\nQuestion:\n"), 1)
                self.assertNotIn("SECRET_TEMPLATE", json.dumps(body))
            first = json.loads((root / "run.json").read_text())
            self.assertEqual(first["status"], "waiting_for_batches")
            # Restart while remote work is running: no new calls or batches.
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            self.assertEqual(len(service.calls), 2)
            self.assertEqual(len(service.submissions), 4)
            service.finish("batch-1")
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            partial = json.loads((root / "run.json").read_text())
            self.assertEqual(len(partial["predictions"]), 6)
            self.assertEqual(partial["status"], "waiting_for_batches")
            service.finish_all()
            report = self.run_pipeline(root, service, resume=True)
            completed = json.loads((root / "run.json").read_text())
            self.assertEqual(completed["run_id"], first["run_id"])
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(len(completed["predictions"]), 24)
            self.assertEqual(report["usage"]["attempts"], 26)
            self.assertAlmostEqual(sum(b["usage"]["cost"] for b in report["batches"]), .12)
            self.assertEqual(len(service.calls), 2)
            self.run_pipeline(root, service, resume=True)
            self.assertEqual(len(service.submissions), 4)

    def test_retries_only_failed_rows_not_invalid_or_truncated_answers(self):
        service = BatchService(fixture())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            self.run_pipeline(root, service)
            service.finish_all(failures={"batch-1": {0: "retry", 1: "invalid", 2: "truncated"}})
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            retry = service.submissions[4]["requests"]
            self.assertEqual(len(retry), 1)
            self.assertEqual(retry[0], service.submissions[0]["requests"][0])
            service.finish("batch-5")
            report = self.run_pipeline(root, service, resume=True)
            self.assertEqual(report["statuses"], {"valid": 22, "invalid": 1, "truncated": 1})
            self.assertEqual(report["usage"]["attempts"], 27)
            self.assertEqual(len(service.calls), 2)

    def test_batches_isolate_exam_attempts_and_retry_only_the_failed_exam(self):
        exams = (fixture(), fixture(True))
        service = BatchService(exams[0])
        service.exams = exams
        models = {model: ModelPolicy() for model in ("a", "b")}
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            options = dict(explorers=models, receivers=models, client=service, output=root,
                           protocol=Protocol(plots=False, repetitions=2), bank_id="bank", answer_mode="batch")
            self.assertIsNone(run_experiment(exams, **options))
            saved = json.loads((root / "run.json").read_text())
            expected = {(model, f"{exam.theory.id}-baseline-{repetition}", "baseline")
                        for model in models for exam in exams for repetition in range(2)}
            expected.update((g["author"], f"{g['theory_id']}-guide-{g['id']}", "assisted")
                            for g in saved["guides"])
            manifests = [json.loads(p.read_text()) for p in (root / "batches").glob("*.json")]
            self.assertEqual(len(manifests), 16)
            self.assertEqual({(b["model"], b["session_id"], b["stage"]) for b in manifests}, expected)
            for batch in manifests:
                self.assertEqual([r["custom_id"] for r in batch["requests"]],
                                 [digest((batch["model"], batch["session_id"], batch["stage"], i))
                                  for i in range(6)])
            failed = next(b for b in manifests if b["model"] == "a" and b["stage"] == "assisted")
            service.finish_all()
            remote = service.remote[failed["remote"]["id"]]
            remote.update(status="failed", results=None, usage=None,
                          error={"code": 503, "message": "provider unavailable"},
                          request_counts={"total": 6, "completed": 0, "failed": 6})
            self.assertIsNone(run_experiment(exams, **options, resume=True))
            self.assertEqual(len(service.submissions), 17)
            self.assertEqual(service.submissions[-1]["requests"], failed["requests"])
            saved = json.loads((root / "run.json").read_text())
            self.assertEqual(len(saved["predictions"]), 90)
            self.assertTrue(all(p["status"] == "valid" for p in saved["predictions"]))
            retry = next(b for b in saved["batches"] if b["id"] == "batch-17")
            self.assertEqual((retry["session_id"], retry["stage"]), (failed["session_id"], failed["stage"]))
            service.finish_all()
            report = run_experiment(exams, **options, resume=True)
            self.assertEqual(report["statuses"], {"valid": 96})
            self.assertEqual(report["usage"]["attempts"], 110)
            run_experiment(exams, **options, resume=True)
            self.assertEqual(len(service.submissions), 17)
            self.assertEqual(len(service.calls), 8)

    def test_failed_exploration_blocks_batches_until_resume_repairs_the_guide(self):
        class FailedThirdExploration(BatchService):
            def complete(self, request, **kwargs):
                notes = self.notes
                if len(self.calls) == 2:
                    self.notes = ""
                try:
                    return super().complete(request, **kwargs)
                finally:
                    self.notes = notes

        service = FailedThirdExploration(fixture())
        settings = {"explorers": {"model": ModelPolicy(concurrency=1)},
                    "protocol": Protocol(plots=False, repetitions=3)}
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with self.assertRaisesRegex(ValueError, "guide preparation failed"):
                self.run_pipeline(root, service, **settings)
            before = json.loads((root / "run.json").read_text())
            self.assertEqual(before["status"], "blocked_on_guides")
            self.assertEqual(before["predictions"], [])
            self.assertEqual(service.submissions, [])
            self.assertFalse((root / "report.json").exists())
            self.assertIsNone(self.run_pipeline(root, service, resume=True, **settings))
            self.assertEqual(len(service.submissions), 6)
            self.assertTrue(all(len(batch["requests"]) == 6 for batch in service.submissions))
            self.assertEqual(len(service.calls), 4)
            service.finish_all()
            report = self.run_pipeline(root, service, resume=True, **settings)
            after = json.loads((root / "run.json").read_text())
        good_ids = {g["id"] for g in before["guides"] if g["status"] == "succeeded"}
        self.assertTrue(good_ids <= {g["id"] for g in after["guides"]})
        self.assertEqual(len(report["rows"]), 1)
        self.assertEqual(report["rows"][0]["guide_failures"], 0)
        self.assertEqual(report["statuses"], {"valid": 36})
        self.assertEqual(report["usage"]["attempts"], 40)
        self.assertEqual(len(service.calls), 4)
        self.assertEqual(len(service.submissions), 6)
        self.assertEqual(after["status"], "completed")

    def test_resume_validates_run_before_network_and_blocks_other_writers(self):
        import fcntl
        service = BatchService(fixture())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            self.run_pipeline(root, service)
            with patch.object(service, "batch", side_effect=AssertionError("no network")):
                with self.assertRaisesRegex(ValueError, "differs"):
                    self.run_pipeline(root, service, resume=True, receivers={"model": ModelPolicy(max_tokens=20)})
                with (root / ".run.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaisesRegex(ValueError, "another process"):
                        self.run_pipeline(root, service, resume=True)

    def test_lost_submit_response_is_not_resubmitted_and_can_be_attached(self):
        service = BatchService(fixture())
        service.lost_submission = True
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with self.assertRaises(OpenRouterError):
                self.run_pipeline(root, service)
            with self.assertRaisesRegex(ValueError, "submission outcome is unknown"):
                self.run_pipeline(root, service, resume=True)
            self.assertEqual(len(service.submissions), 1)
            local_id = next((root / "batches").glob("*.json")).stem
            service.finish("batch-1")
            service.lost_submission = False
            self.assertIsNone(self.run_pipeline(root, service, resume=True,
                                                attach_batches=[(local_id, "batch-1")]))
            self.assertEqual(len(service.submissions), 4)
            service.finish_all()
            report = self.run_pipeline(root, service, resume=True)
            self.assertEqual(report["statuses"], {"valid": 24})
            self.assertEqual(len(service.calls), 2)
            self.assertEqual(len(service.submissions), 4)

    def test_failed_compression_resumes_without_repeating_exploration(self):
        class LongExploration(BatchService):
            compression_calls = 0

            def complete(self, request, **kwargs):
                if "approximately 500 tokens" not in request.prompt:
                    return super().complete(request, **kwargs)
                self.compression_calls += 1
                original = self.notes
                self.notes = "" if self.compression_calls == 1 else "A short guide."
                try:
                    chat = replace(request, messages=({"role": "user", "content": request.prompt},))
                    result = super().complete(chat, **kwargs)
                    return replace(result, request=request)
                finally:
                    self.notes = original

        service = LongExploration(fixture(), notes="Long notes. " * 2000)
        settings = {"protocol": Protocol(plots=False, repetitions=1)}
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with self.assertRaisesRegex(ValueError, "guide preparation failed"):
                self.run_pipeline(root, service, **settings)
            self.assertEqual(len(service.calls), 2)
            self.assertEqual(service.submissions, [])
            self.assertFalse((root / "report.json").exists())
            self.run_pipeline(root, service, resume=True, **settings)
            self.assertEqual(len(service.calls), 3)
            source_calls = [r for _, r, _ in service.calls if "approximately 500 tokens" not in r.prompt]
            self.assertEqual(len(source_calls), 1)
            self.assertEqual(len(service.submissions), 2)
            entries = [entry for payload in service.submissions for entry in payload["requests"]]
            self.assertEqual(sum("A short guide." in r["body"]["messages"][0]["content"] for r in entries), 6)
            service.finish_all()
            report = self.run_pipeline(root, service, resume=True, **settings)
            self.assertEqual(len(service.calls), 3)
            self.assertEqual(report["compression_usage"]["attempts"], 2)
            self.assertAlmostEqual(report["compression_usage"]["cost"]["reported"], .02)
            self.assertEqual(report["rows"][0]["guide_failures"], 0)

    def test_watch_recovers_a_failed_poll_without_resubmitting(self):
        service = BatchService(fixture())
        original = service.batch
        gets, posts = [], []

        def batch(method, batch_id=None, payload=None):
            if method == "POST":
                posts.append(payload)
                if len(posts) == 1:
                    raise OpenRouterError("rate limited", status_code=429)
            if method == "GET":
                gets.append(batch_id)
                if len(gets) == 1:
                    raise OpenRouterError("unavailable", status_code=503)
                service.finish(batch_id)
            return original(method, batch_id, payload)

        service.batch = batch
        with TemporaryDirectory() as directory, patch("equational.experiments_utility.structural.sleep"):
            report = self.run_pipeline(Path(directory) / "run", service, watch=True)
        self.assertEqual(report["statuses"], {"valid": 24})
        self.assertEqual(len(service.submissions), 4)
        self.assertEqual(len(gets), 5)
        self.assertEqual(len(posts), 5)

    def test_in_flight_budget_rejected_submission_waits_across_resume(self):
        service = BatchService(fixture())
        original = service.batch
        posts = []

        def batch(method, batch_id=None, payload=None):
            if method == "POST":
                posts.append(payload)
                if len(posts) == 1:
                    raise OpenRouterError("temporary hold", status_code=402,
                                          metadata=IN_FLIGHT, retry_after_seconds=120)
            return original(method, batch_id, payload)

        service.batch = batch
        with TemporaryDirectory() as directory, patch("equational.inference.batch.time", return_value=1000) as clock:
            root = Path(directory) / "run"
            self.assertIsNone(self.run_pipeline(root, service))
            self.assertEqual(len(service.submissions), 3)
            rejected = next(json.loads(p.read_text()) for p in (root / "batches").glob("*.json")
                            if json.loads(p.read_text())["state"] == "rejected")
            self.assertEqual(rejected["error_metadata"], IN_FLIGHT)
            self.assertEqual(rejected["retry_at"], 1120)
            service.finish_all()
            clock.return_value = 1119
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            self.assertEqual(len(posts), 4)
            self.assertEqual(len(json.loads((root / "run.json").read_text())["predictions"]), 18)
            clock.return_value = 1120
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            self.assertEqual(len(posts), 5)
            self.assertEqual(posts[-1], posts[0])
            service.finish_all()
            report = self.run_pipeline(root, service, resume=True)
            self.assertEqual(report["statuses"], {"valid": 24})
            self.assertEqual(report["usage"]["attempts"], 32)
            self.assertEqual(len(service.calls), 2)

    def test_in_flight_budget_batch_results_retry_only_eligible_questions(self):
        for form, metadata in (("error", IN_FLIGHT), ("response", IN_FLIGHT),
                               ("error", None), ("response", {"limit_source": "openrouter_credits"})):
            with self.subTest(form=form, metadata=metadata), TemporaryDirectory() as directory:
                root = Path(directory) / "run"
                service = BatchService(fixture())
                self.run_pipeline(root, service)
                service.finish_all()
                entry = service.remote["batch-1"]["results"][0]
                error = {"code": 402, "metadata": metadata, "message": "credit limit"}
                if form == "error":
                    entry.update(response=None, error=error)
                else:
                    entry["response"] = {"status_code": 402, "body": {"error": error}}
                if metadata == IN_FLIGHT:
                    self.assertIsNone(self.run_pipeline(root, service, resume=True))
                    retried = service.submissions[-1]["requests"]
                    self.assertEqual(len(retried), 1)
                    self.assertEqual(retried[0]["custom_id"], entry["custom_id"])
                    service.finish_all()
                    self.assertEqual(self.run_pipeline(root, service, resume=True)["statuses"], {"valid": 24})
                    self.assertEqual(len(service.submissions), 5)
                else:
                    with self.assertRaisesRegex(ValueError, "1 answer requests remain unresolved"):
                        self.run_pipeline(root, service, resume=True)
                    saved = json.loads((root / "run.json").read_text())
                    missing = next(p for p in saved["predictions"] if p["status"] == "unresolved")
                    self.assertIsNone(missing["correct"])
                    self.assertEqual(len(service.submissions), 4)

    def test_exhausted_budget_rejections_leave_the_run_unresolved(self):
        service = BatchService(fixture())
        for metadata in (IN_FLIGHT, {"limit_source": "openrouter_credits"}):
            with self.subTest(metadata=metadata), TemporaryDirectory() as directory, \
                    patch.object(service, "batch", side_effect=OpenRouterError(
                        "credit limit", status_code=402, metadata=metadata)) as submit, \
                    patch("equational.experiments_utility.structural.sleep"):
                root = Path(directory) / "run"
                if metadata == IN_FLIGHT:
                    with self.assertRaisesRegex(ValueError, "24 answer requests remain unresolved"):
                        self.run_pipeline(root, service, watch=True)
                    saved = json.loads((root / "run.json").read_text())
                    self.assertEqual(saved["status"], "unresolved")
                    self.assertTrue(all(p["correct"] is None for p in saved["predictions"]))
                    self.assertEqual(submit.call_count, 12)  # Three attempts for each of four exams.
                    with self.assertRaisesRegex(ValueError, "24 answer requests remain unresolved"):
                        self.run_pipeline(root, service, resume=True)
                    self.assertEqual(submit.call_count, 12)
                else:
                    with self.assertRaises(OpenRouterError):
                        self.run_pipeline(root, service, watch=True)
                    self.assertEqual(submit.call_count, 1)
                self.assertFalse((root / "report.json").exists())

    def test_in_flight_budget_whole_batch_retry_requires_zero_completions(self):
        for completed in (0, 1):
            with self.subTest(completed=completed), TemporaryDirectory() as directory:
                root = Path(directory) / "run"
                service = BatchService(fixture())
                self.run_pipeline(root, service)
                service.finish_all()
                service.remote["batch-1"].update(status="failed", results=None,
                    error={"code": 402, "metadata": IN_FLIGHT},
                    request_counts={"total": 6, "completed": completed, "failed": 6 - completed})
                if completed == 0:
                    self.assertIsNone(self.run_pipeline(root, service, resume=True))
                    self.assertEqual(service.submissions[-1]["requests"], service.submissions[0]["requests"])
                    service.finish_all()
                    self.assertEqual(self.run_pipeline(root, service, resume=True)["statuses"], {"valid": 24})
                    self.assertEqual(len(service.submissions), 5)
                else:
                    with self.assertRaisesRegex(ValueError, "6 answer requests remain unresolved"):
                        self.run_pipeline(root, service, resume=True)
                    self.assertEqual(len(service.submissions), 4)

    def test_retries_are_bounded_and_missing_results_are_not_replayed(self):
        service = BatchService(fixture())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            self.run_pipeline(root, service)
            service.finish_all(failures={"batch-1": {0: "retry"}})
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            service.finish("batch-5", failures={0: "retry"})
            self.assertIsNone(self.run_pipeline(root, service, resume=True))
            service.finish("batch-6", failures={0: "retry"})
            for watch in (True, False):
                with self.assertRaisesRegex(ValueError, "1 answer requests remain unresolved"):
                    self.run_pipeline(root, service, resume=True, watch=watch)
            saved = json.loads((root / "run.json").read_text())
            self.assertEqual(saved["status"], "unresolved")
            self.assertEqual(sum(p["status"] == "valid" for p in saved["predictions"]), 23)
            missing = next(p for p in saved["predictions"] if p["status"] == "unresolved")
            self.assertIsNone(missing["prediction"])
            self.assertIsNone(missing["correct"])
            self.assertIsNone(missing["original"]["correct"])
            self.assertEqual(saved["usage"]["attempts"], 28)
            self.assertFalse((root / "report.json").exists())
            self.assertFalse((root / "report.md").exists())
            self.assertEqual(len(service.submissions), 6)
        service = BatchService(fixture())
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            self.run_pipeline(root, service)
            service.finish("batch-1")
            service.remote["batch-1"]["results"].pop()
            with self.assertRaisesRegex(ValueError, "missing results"):
                self.run_pipeline(root, service, resume=True)
            self.assertEqual(len(service.submissions), 4)

    def test_unresolved_batch_preserves_other_batches_and_blocks_scoring(self):
        from equational.experiments_utility.analysis import aggregate
        from equational.evaluation.completion_curves import load_runs

        models = {model: ModelPolicy() for model in ("a", "b")}
        settings = dict(explorers=models, receivers=models, batch_providers={})
        for status, completed in (("failed", 0), ("expired", 1), ("cancelled", 0)):
            with self.subTest(status=status), TemporaryDirectory() as directory:
                root = Path(directory) / "run"
                service = BatchService(fixture())
                self.run_pipeline(root, service, **settings)
                self.assertEqual(len(service.submissions), 8)
                service.remote["batch-1"].update(status=status, error={"code": "provider_error"})
                service.remote["batch-1"]["request_counts"]["completed"] = completed
                self.assertIsNone(self.run_pipeline(root, service, resume=True, **settings))
                waiting = json.loads((root / "run.json").read_text())
                self.assertEqual(waiting["status"], "waiting_for_batches")
                self.assertEqual(len(waiting["predictions"]), 6)
                self.assertTrue(all(p["status"] == "unresolved" and p["correct"] is None
                                    for p in waiting["predictions"]))
                # The other exams remain active and their results are still collected.
                service.finish_all()
                with self.assertRaisesRegex(ValueError, "6 answer requests remain unresolved"):
                    self.run_pipeline(root, service, resume=True, watch=True, **settings)
                saved = json.loads((root / "run.json").read_text())
                self.assertEqual(saved["status"], "unresolved")
                self.assertEqual(len(saved["predictions"]), 48)
                self.assertEqual(sum(p["status"] == "valid" for p in saved["predictions"]), 42)
                persisted = [json.loads(path.read_text())
                             for path in (root / "exams" / "audit" / "predictions").glob("*.json")]
                self.assertEqual(len(persisted), 48)
                self.assertEqual(sum(p["correct"] is None for p in persisted), 6)
                self.assertEqual(len(service.submissions), 8)
                self.assertEqual(len(service.calls), 4)
                self.assertFalse((root / "report.json").exists())
                self.assertFalse((root / "report.md").exists())
                self.assertFalse((root / "plots").exists())
                with self.assertRaisesRegex(ValueError, "unresolved answer requests"):
                    aggregate((fixture(),), (), models, saved["predictions"])
                with self.assertRaisesRegex(ValueError, "incomplete experiment"):
                    load_runs([root / "run.json"])

    def test_standard_response_survives_crash_before_outcome_persistence(self):
        request = ModelRequest(RequestKind.CHEATSHEET, "Explore.", OutputBudget(10000, BudgetUnit.TOKENS))
        job = RequestJob("exploration-0", "model", "exploration-001", None, request)
        payload = {"id": "generation", "model": "model", "provider": "mock",
                   "choices": [{"finish_reason": "stop", "message": {
                       "role": "assistant", "content": "A saved guide.", "reasoning": "Some reasoning."}}],
                   "usage": {"completion_tokens": 15, "cost": .01}}
        client = OpenRouterClient("offline-key")
        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen") as http:
            root = Path(directory)
            http.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
            with patch("equational.inference.execution._save_outcome", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    execute_request(job, client, ModelPolicy().execution, ExecutionSettings(), root, resume=True)
            outcome = execute_request(job, client, ModelPolicy().execution, ExecutionSettings(), root, resume=True)
            again = execute_request(job, client, ModelPolicy().execution, ExecutionSettings(), root, resume=True)
            self.assertEqual(outcome, again)
            self.assertEqual(outcome.completion.content, "A saved guide.")
            self.assertEqual(outcome.completion.assistant_message["reasoning"], "Some reasoning.")
            self.assertEqual(http.call_count, 1)

    def test_batch_transport_submits_and_polls_the_documented_endpoint(self):
        client = OpenRouterClient("offline-key")
        payload = {"endpoint": "/v1/chat/completions", "model": "model",
                   "requests": [{"custom_id": "question-1", "body": {"messages": [
                       {"role": "user", "content": "Question"}], "max_completion_tokens": 10000}}]}
        with patch("equational.inference.openrouter.urlopen") as http:
            http.return_value.__enter__.return_value.read.return_value = b'{"id":"batch-1","status":"validating"}'
            client.batch("POST", payload=payload)
            submitted = http.call_args.args[0]
            self.assertEqual(submitted.full_url, "https://openrouter.ai/api/v1/batches")
            self.assertEqual(submitted.method, "POST")
            self.assertEqual(json.loads(submitted.data), payload)
            client.batch("GET", "batch-1")
            polled = http.call_args.args[0]
            self.assertEqual(polled.full_url, "https://openrouter.ai/api/v1/batches/batch-1")
            self.assertEqual(polled.method, "GET")
            self.assertIsNone(polled.data)


if __name__ == "__main__":
    unittest.main()
