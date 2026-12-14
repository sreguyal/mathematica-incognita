"""Temporary credit holds are retried without repeating generated answers."""

from io import BytesIO
from http.client import IncompleteRead
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from equational.inference.execution import ExecutionSettings, RequestJob, execute_request
from equational.inference.openrouter import OpenRouterClient
from equational.inference.policy import ModelPolicy
from equational.inference.records import BudgetUnit, ModelRequest, OutputBudget, RequestKind


IN_FLIGHT = {"limit_source": "openrouter_in_flight_budget", "reason": "in_flight_budget_exhausted"}
PAYLOAD = {"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"follows"}'}}],
           "usage": {"completion_tokens": 5, "cost": .01}}


def rejection(metadata=IN_FLIGHT):
    # The message alone must never make an ordinary credit error retryable.
    body = {"error": {"code": 402, "message": "Wait for in-flight requests", "metadata": metadata}}
    return HTTPError("https://openrouter.ai/api/v1/chat/completions", 402, "Payment Required",
                     {"Retry-After": "120"}, BytesIO(json.dumps(body).encode()))


def response(payload=PAYLOAD):
    result = MagicMock()
    result.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    return result


class BudgetRetryTests(unittest.TestCase):
    def test_service_tier_is_sent_in_http_body_only_when_requested(self):
        request = ModelRequest(RequestKind.BASELINE_ANSWER, "Question?", OutputBudget(10000, BudgetUnit.TOKENS))
        job = RequestJob("exam", "model", "baseline", 0, request)
        for tier in (None, "flex"):
            with self.subTest(tier=tier), patch("equational.inference.openrouter.urlopen", return_value=response()) as http:
                outcome = execute_request(job, OpenRouterClient("offline-key"),
                    replace(ModelPolicy().execution, service_tier=tier), ExecutionSettings(), None)
                self.assertEqual(outcome.status, "succeeded")
                body = json.loads(http.call_args.args[0].data)
                if tier is None:
                    self.assertNotIn("service_tier", body)
                else:
                    self.assertEqual(body["service_tier"], tier)

    def run_request(self, root, *, resume=False, retry_transport_errors=False):
        request = ModelRequest(RequestKind.BASELINE_ANSWER, "Question?", OutputBudget(10000, BudgetUnit.TOKENS))
        job = RequestJob("exam", "model", "baseline", 0, request)
        return execute_request(job, OpenRouterClient("offline-key"), ModelPolicy().execution,
                               ExecutionSettings(max_attempts=3), root, resume=resume,
                               retry_transport_errors=retry_transport_errors)

    def test_lost_response_requires_explicit_retry_and_preserves_failed_attempt(self):
        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen") as http, \
                patch("equational.inference.execution.sleep"):
            root = Path(directory)
            http.side_effect = [IncompleteRead(b"partial"), response()]
            failed = self.run_request(root, resume=True)
            self.assertEqual(failed.status, "failed")
            self.assertEqual(self.run_request(root, resume=True), failed)
            self.assertEqual(http.call_count, 1)
            recovered = self.run_request(root, resume=True, retry_transport_errors=True)
            self.assertEqual(recovered.status, "succeeded")
            self.assertEqual(recovered.attempts[0], failed.attempts[0])
            self.assertEqual(len(recovered.attempts), 2)
            self.assertEqual(http.call_args_list[0].args[0].data, http.call_args_list[1].args[0].data)
            self.assertEqual(self.run_request(root, resume=True, retry_transport_errors=True), recovered)
            self.assertEqual(http.call_count, 2)

    def test_explicit_transport_retries_remain_bounded_and_do_not_retry_other_errors(self):
        for error, count in ((IncompleteRead(b"partial"), 3), (ValueError("local bug"), 1),
                             (rejection(None), 1)):
            with self.subTest(error=error), TemporaryDirectory() as directory, \
                    patch("equational.inference.openrouter.urlopen", side_effect=error) as http, \
                    patch("equational.inference.execution.sleep"):
                root = Path(directory)
                result = self.run_request(root, resume=True, retry_transport_errors=True)
                self.assertEqual(self.run_request(root, resume=True, retry_transport_errors=True), result)
                self.assertEqual(http.call_count, count)

    def test_http_budget_hold_retries_with_header_and_keeps_audit(self):
        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen") as http, \
                patch("equational.inference.execution.sleep") as sleep:
            root = Path(directory)
            http.side_effect = [rejection(), response()]
            outcome = self.run_request(root)
            self.assertEqual(outcome.status, "succeeded")
            self.assertEqual(len(outcome.attempts), 2)
            self.assertEqual(outcome.attempts[0].error_metadata, IN_FLIGHT)
            self.assertEqual(outcome.attempts[0].retry_after_seconds, 120)
            self.assertGreater(sleep.call_args.args[0], 119)
            self.assertLessEqual(sleep.call_args.args[0], 120)
            self.assertEqual(http.call_args_list[0].args[0].data, http.call_args_list[1].args[0].data)
            self.assertEqual(self.run_request(root, resume=True), outcome)
            self.assertEqual(http.call_count, 2)
            audit = json.loads(next(root.rglob("baseline-001.json")).read_text())
            self.assertEqual(audit["attempts"][0]["error_metadata"], IN_FLIGHT)

    def test_resume_during_budget_wait_preserves_classification_and_delay(self):
        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen") as http, \
                patch("equational.inference.execution.sleep") as sleep:
            root = Path(directory)
            http.side_effect = [rejection(), response()]
            sleep.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                self.run_request(root, resume=True)
            self.assertEqual(http.call_count, 1)
            sleep.side_effect = None
            result = self.run_request(root, resume=True)
            self.assertEqual(result.status, "succeeded")
            self.assertEqual(result.attempts[0].error_metadata, IN_FLIGHT)
            self.assertGreater(sleep.call_args.args[0], 119)
            self.assertEqual(http.call_count, 2)

    def test_only_explicit_temporary_budget_errors_are_retried(self):
        for metadata in (None, {}, [], {"reason": "in_flight_budget_exhausted"},
                         {"limit_source": "openrouter_credits"}, {"limit_source": "openrouter_key_limit"}):
            with self.subTest(metadata=metadata), TemporaryDirectory() as directory, \
                    patch("equational.inference.openrouter.urlopen", side_effect=rejection(metadata)) as http, \
                    patch("equational.inference.execution.sleep") as sleep:
                outcome = self.run_request(Path(directory), resume=True)
                self.assertEqual(outcome.status, "failed")
                self.assertEqual(len(outcome.attempts), 1)
                self.assertEqual(http.call_count, 1)
                sleep.assert_not_called()

    def test_budget_retries_remain_bounded_after_resume(self):
        def rejected(*args, **kwargs):
            raise rejection()

        with TemporaryDirectory() as directory, \
                patch("equational.inference.openrouter.urlopen", side_effect=rejected) as http, \
                patch("equational.inference.execution.sleep") as sleep:
            root = Path(directory)
            result = self.run_request(root, resume=True)
            self.assertEqual(result.status, "failed")
            self.assertEqual(len(result.attempts), 3)
            self.assertEqual(self.run_request(root, resume=True), result)
            self.assertEqual(http.call_count, 3)
            self.assertEqual(sleep.call_count, 2)

    def test_budget_error_after_generated_output_is_not_retried(self):
        payload = {**PAYLOAD, "choices": [{"finish_reason": "error", "message": {"content": "Partial answer"},
                   "error": {"code": 402, "metadata": IN_FLIGHT}}]}
        with TemporaryDirectory() as directory, \
                patch("equational.inference.openrouter.urlopen", return_value=response(payload)) as http, \
                patch("equational.inference.execution.sleep") as sleep:
            root = Path(directory)
            result = self.run_request(root, resume=True)
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.completion.content, "Partial answer")
            self.assertEqual(result.attempts[0].error_metadata, IN_FLIGHT)
            self.assertEqual(self.run_request(root, resume=True), result)
            self.assertEqual(http.call_count, 1)
            sleep.assert_not_called()

    def test_raw_budget_error_survives_crash_before_audit_is_saved(self):
        with TemporaryDirectory() as directory, patch("equational.inference.openrouter.urlopen") as http, \
                patch("equational.inference.execution.sleep"):
            root = Path(directory)
            http.side_effect = [rejection(), response()]
            with patch("equational.inference.execution._save_outcome", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_request(root)
            result = self.run_request(root, resume=True)
            self.assertEqual(result.status, "succeeded")
            self.assertEqual(result.attempts[0].error_metadata, IN_FLIGHT)
            self.assertEqual(http.call_count, 2)
