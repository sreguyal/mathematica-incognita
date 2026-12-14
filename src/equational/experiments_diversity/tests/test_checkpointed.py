"""Offline tests for batch tool turns, standard routing and restart safety."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from equational.certification.certifier import CertificationSettings
from equational.experiments_diversity.checkpointed import PersistentChecker, run_checkpointed
from equational.experiments_diversity.config import CheckerProtocol
from equational.inference.openrouter import OpenRouterError, _completion_from_payload, request_payload
from equational.inference.policy import ModelPolicy
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


THEORIES = (Theory("idem", (parse_identity("x*x=x"),)),
            Theory("left", (parse_identity("x*y=x"),)))
POLICY = ModelPolicy(max_tokens=100, reasoning="medium", concurrency=1)
PROTOCOL = CheckerProtocol(repetitions=2, checker_quota=2, concurrency=4)


class Service:
    def __init__(self, *, standard=False, expected_tier=None):
        self.standard = standard
        self.expected_tier = expected_tier
        self.posts, self.calls, self.remote = [], [], {}
        self.lose_post = False

    def response(self, body):
        count = sum(m["role"] == "tool" for m in body["messages"])
        if count < 2:
            message = {"role": "assistant", "content": "", "tool_calls": [{"id": f"call-{count}", "type": "function",
                       "function": {"name": "check_entailment", "arguments": '{"conclusion":"x=x"}'}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "Finished exploration."}
            finish = "stop"
        return {"id": f"fake-{count}", "model": "test/model", "provider": "mock",
                "choices": [{"message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 7, "total_tokens": 10, "cost": .01}}

    def complete(self, request, *, model, reasoning=None, service_tier=None, on_response=None):
        if not self.standard:
            raise AssertionError("Batch exploration must never call the standard endpoint")
        assert service_tier == self.expected_tier
        body = request_payload(request, model, reasoning, service_tier=service_tier)
        self.calls.append(body)
        response = self.response(body)
        if on_response:
            on_response(response)
        return _completion_from_payload(request, model, response)

    def batch(self, method, batch_id=None, payload=None):
        if self.standard:
            raise AssertionError("Standard exploration must never use batches")
        if method == "GET":
            return deepcopy(self.remote[batch_id])
        self.posts.append(deepcopy(payload))
        bid = f"batch-{len(self.posts)}"
        self.remote[bid] = {"id": bid, "model": payload["model"], "status": "in_progress", "results": None,
                            "request_counts": {"total": len(payload["requests"]), "completed": 0, "failed": 0}}
        if self.lose_post:
            raise OpenRouterError("Lost acknowledgment after accepting batch")
        return deepcopy(self.remote[bid])

    def finish(self):
        for i, payload in enumerate(self.posts, 1):
            bid = f"batch-{i}"
            if self.remote[bid]["status"] == "completed":
                continue
            self.remote[bid].update(status="completed", results=[
                {"custom_id": entry["custom_id"], "response": {"status_code": 200, "body": self.response(entry["body"])}}
                for entry in reversed(payload["requests"])])


class CheckpointedTests(unittest.TestCase):
    def advance(self, root, service, **kwargs):
        args = dict(model="test/model", policy=POLICY, protocol=PROTOCOL, output=root,
                    mode="standard" if service.standard else "batch", provider=None if service.standard else "mock",
                    watch=False, client=service, progress=lambda message: None)
        args.update(kwargs)
        return run_checkpointed(THEORIES, **args)

    def test_batch_rounds_group_sessions_and_replay_checker_verdicts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "batch"
            service = Service()
            first = self.advance(root, service)
            self.assertEqual(first["status"], "waiting_for_batches")
            self.assertEqual(len(service.posts), 1)
            self.assertEqual(len(service.posts[0]["requests"]), 4)
            self.assertEqual(service.posts[0]["provider"], {"only": ["mock"]})
            self.advance(root, service)
            self.assertEqual(len(service.posts), 1)
            service.finish()
            self.advance(root, service)
            self.assertEqual(len(service.posts), 2)
            for entry in service.posts[1]["requests"]:
                self.assertEqual(entry["body"]["max_tokens"], 93)
                self.assertEqual(entry["body"]["messages"][-1]["content"], "proved")
                self.assertEqual(entry["body"]["messages"][-1]["role"], "tool")
            # Replaying pending turns must not rerun a bounded checker search.
            with patch.object(PersistentChecker, "_check", side_effect=AssertionError("Repeated checker search")):
                self.advance(root, service)
            service.finish()
            self.advance(root, service)
            self.assertEqual(len(service.posts), 3)
            for entry in service.posts[2]["requests"]:
                self.assertEqual(entry["body"]["max_tokens"], 86)
                self.assertEqual(entry["body"]["tool_choice"], "none")
            service.finish()
            with patch.object(PersistentChecker, "_check", side_effect=AssertionError("Repeated checker search")):
                final = self.advance(root, service)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(len(final["runs"]), 4)
            self.assertEqual(final["usage"]["completion_tokens"]["reported"], 84)
            self.assertEqual(final["usage"]["cost"]["reported"], .12)
            self.advance(root, service)
            self.assertEqual(len(service.posts), 3)
            self.assertEqual(service.calls, [])

    def test_standard_mode_and_batch_mode_preserve_the_same_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            standard = Service(standard=True)
            final = self.advance(root / "standard", standard)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(len(standard.calls), 12)
            self.assertTrue(all("service_tier" not in body for body in standard.calls))
            batch = Service()
            for _ in range(4):
                self.advance(root / "batch", batch)
                batch.finish()
            def transcripts(path):
                rows = [json.loads(p.read_text()) for p in path.glob('responses/*/*/audit/conversation.json')]
                return {(r['theory_id'], r['repetition']): (r['messages'], r['checks_used'], r['output_tokens_remaining']) for r in rows}
            self.assertEqual(transcripts(root / "standard"), transcripts(root / "batch"))
            self.advance(root / "standard", standard)
            self.assertEqual(len(standard.calls), 12)

    def test_lost_post_acknowledgment_requires_attach_not_duplicate_post(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = Service()
            service.lose_post = True
            with self.assertRaisesRegex(OpenRouterError, "Lost acknowledgment"):
                self.advance(root, service)
            service.lose_post = False
            with self.assertRaisesRegex(ValueError, "submission outcome is unknown"):
                self.advance(root, service)
            self.assertEqual(len(service.posts), 1)
            local = next((root / "batches").glob('*.json')).stem
            self.advance(root, service, attach_batches={local: "batch-1"})
            self.assertEqual(len(service.posts), 1)

    def test_flex_applies_to_every_turn_and_is_frozen_on_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = Service(standard=True, expected_tier="flex")
            result = self.advance(root, service, service_tier="flex")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(service.calls), 12)
            self.assertTrue(all(body["service_tier"] == "flex" for body in service.calls))
            self.assertEqual(json.loads((root / "plan.json").read_text())["service_tiers"], {"test/model": "flex"})
            self.advance(root, service, service_tier="flex")
            self.assertEqual(len(service.calls), 12)
            with self.assertRaisesRegex(ValueError, "plan differs"):
                self.advance(root, service)
            self.assertEqual(service.posts, [])

    def test_checker_replay_restores_cache_and_rejects_changed_request(self):
        with TemporaryDirectory() as tmp:
            checker = PersistentChecker(THEORIES[0], 2, CertificationSettings(), tmp)
            self.assertEqual(checker.call("check_entailment", '{"conclusion":"x=x"}'), "proved")
            replay = PersistentChecker(THEORIES[0], 2, CertificationSettings(), tmp)
            with patch.object(replay, "_check", side_effect=AssertionError("Unexpected search")):
                self.assertEqual(replay.call("check_entailment", '{"conclusion":"x=x"}'), "proved")
            self.assertEqual(replay.used, 1)
            self.assertEqual(len(replay.checker.context.evidence), 1)
            changed = PersistentChecker(THEORIES[0], 2, CertificationSettings(), tmp)
            with self.assertRaisesRegex(ValueError, "Saved checker request differs"):
                changed.call("check_entailment", '{"conclusion":"x=y"}')

    def test_plan_changes_and_concurrent_workers_are_rejected(self):
        import fcntl
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = Service()
            self.advance(root, service)
            with self.assertRaisesRegex(ValueError, "plan differs"):
                self.advance(root, service, policy=ModelPolicy(max_tokens=101))
            with (root / ".run.lock").open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "Another worker"):
                    self.advance(root, service)
            self.assertEqual(len(service.posts), 1)

    def test_standard_interruption_after_saved_response_recovers_without_duplicate_spend(self):
        class Interrupted(Service):
            def __init__(self):
                super().__init__(standard=True)
                self.interrupt = True

            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                if self.interrupt and any(m["role"] == "tool" for m in request.messages):
                    self.interrupt = False
                    raise KeyboardInterrupt
                return result

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = Interrupted()
            protocol = CheckerProtocol(repetitions=1, checker_quota=2, concurrency=1)
            with self.assertRaises(KeyboardInterrupt):
                self.advance(root, service, protocol=protocol)
            # Saved response is replayed; completed artifacts from other jobs are reused.
            result = self.advance(root, service, protocol=protocol)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(service.calls), 6)

    def test_checker_replay_restores_countermodels_and_unknowns(self):
        from dataclasses import asdict
        from equational.certification.evidence import EntailmentCheck
        theory = THEORIES[0]
        with TemporaryDirectory() as tmp:
            first = PersistentChecker(theory, 3, CertificationSettings(), tmp)
            refuted = EntailmentCheck(theory.axioms, parse_identity("x=y"), "refuted", "test",
                                     countermodel=((0, 0), (1, 1)))
            with patch.object(first, "_check", return_value=asdict(refuted)):
                first.call("check_entailment", '{"conclusion":"x=y"}')
            unresolved = EntailmentCheck(theory.axioms, parse_identity("x*y=y*x"), "unresolved", "test", detail="bounded search")
            with patch.object(first, "_check", return_value=asdict(unresolved)):
                first.call("check_entailment", '{"conclusion":"x*y=y*x"}')
            replay = PersistentChecker(theory, 3, CertificationSettings(), tmp)
            with patch.object(replay, "_check", side_effect=AssertionError("Unexpected search")):
                replay.call("check_entailment", '{"conclusion":"x=y"}')
                replay.call("check_entailment", '{"conclusion":"x*y=y*x"}')
            self.assertIn(refuted.countermodel, replay.checker.context.countermodels)
            self.assertEqual(len(replay.checker.context.unknowns), 1)


if __name__ == "__main__":
    unittest.main()
