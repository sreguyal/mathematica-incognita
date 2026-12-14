from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.exploration.artifacts import ExplorationArtifact
from equational.exploration.truncation import recover_truncated_exploration
from equational.inference.execution import RequestOutcome, RequestAttempt
from equational.inference.openrouter import OpenRouterCompletion, OpenRouterUsage
from equational.inference.policy import ModelPolicy
from equational.inference.records import ModelRequest, OutputBudget, BudgetUnit, RequestKind
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


THEORY = Theory("test", (parse_identity("x*x=x"),))
SOURCE = ExplorationArtifact("", THEORY.text, "structural_exploration", "Explore.",
    "any/explorer", {}, {}, "failed", "length", ())


def interrupted(message, history=()):
    request = ModelRequest(RequestKind.CHEATSHEET, "Explore.", OutputBudget(1000, BudgetUnit.TOKENS),
                           messages=history or None)
    completion = OpenRouterCompletion(request, SOURCE.model, SOURCE.model, "mock", "", "length",
        "mock", OpenRouterUsage(completion_tokens=1000), assistant_message=message)
    return RequestOutcome("exploration", SOURCE.model, "exploration-001", None, request, "truncated",
                          (RequestAttempt("now", 1, completion),))


class Client:
    def __init__(self, text="Idempotence holds; commutativity remains unproved.", finish="stop", tokens=40):
        self.calls = []
        self.text, self.finish, self.tokens = text, finish, tokens

    def complete(self, request, *, model, reasoning=None, on_response=None):
        self.calls.append((request, model, reasoning))
        return OpenRouterCompletion(request, model, model, "mock", self.text, self.finish, "mock",
                                    OpenRouterUsage(completion_tokens=self.tokens))


class TruncationTests(unittest.TestCase):
    def test_one_call_includes_chronological_corrections_and_separate_budget(self):
        outcome = interrupted({"role": "assistant", "reasoning_content": "Correction: that proof is invalid."},
            ({"role": "assistant", "reasoning_details": [
                {"type": "reasoning.text", "text": "Early claim: commutativity is proved."}]},
             {"role": "tool", "content": "Counterexample found."}))
        client = Client()
        with TemporaryDirectory() as root:
            guide, call = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client,
                root=root, policy=ModelPolicy(max_tokens=3000, reasoning=None), model="other/summarizer")
        self.assertEqual(len(client.calls), 1)
        request, model, reasoning = client.calls[0]
        self.assertEqual(model, "other/summarizer")
        self.assertIsNone(reasoning)
        self.assertEqual(request.output_budget.limit, 3000)
        self.assertIn("approximately 100 tokens", request.prompt)
        self.assertLess(request.prompt.index("Early claim:"), request.prompt.index("Correction:"))
        self.assertIn("Counterexample found.", request.prompt)
        self.assertIn("Discard consequences", request.prompt)
        self.assertTrue(guide.reusable)
        self.assertEqual(guide.source['source_artifact_id'], SOURCE.artifact_id)
        self.assertFalse(SOURCE.reusable)

    def test_native_thinking_blocks_are_readable_but_encrypted_blocks_are_not(self):
        client = Client()
        with TemporaryDirectory() as root:
            guide, _ = recover_truncated_exploration(THEORY, SOURCE, [interrupted({
                "role": "assistant", "content": [{"type": "thinking", "thinking": "A surviving observation."},
                {"type": "redacted_thinking", "data": "SECRET"}],
                "reasoning_details": [{"type": "reasoning.encrypted", "data": "SECRET"}]})],
                100, client, root=root)
        self.assertTrue(guide.reusable)
        self.assertIn("A surviving observation.", client.calls[0][0].prompt)
        self.assertNotIn("SECRET", client.calls[0][0].prompt)

    def test_encrypted_only_progress_is_forwarded_unchanged_to_original_model(self):
        message = {"role": "assistant", "content": "", "reasoning_details": [
            {"type": "reasoning.encrypted", "data": "opaque", "signature": "signed", "index": 0}]}
        outcome = interrupted(message, ({"role": "user", "content": "Original exploration prompt."},))
        original = deepcopy(message)
        client = Client()
        with TemporaryDirectory() as root:
            guide, call = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client, root=root)
        self.assertTrue(guide.reusable)
        self.assertEqual(len(client.calls), 1)
        request, model, reasoning = client.calls[0]
        self.assertEqual(request.messages[-2], original)
        self.assertEqual(request.messages[0]['content'], 'Original exploration prompt.')
        self.assertEqual(request.messages[-1]['role'], 'user')
        self.assertEqual(message, original)
        self.assertEqual(reasoning.context, 'all_turns')
        self.assertTrue(guide.source['provider_reasoning_forwarded'])

    def test_encrypted_only_progress_cannot_be_sent_to_different_model(self):
        client = Client()
        with TemporaryDirectory() as root:
            guide, call = recover_truncated_exploration(THEORY, SOURCE, [interrupted({
                "role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}]})],
                100, client, root=root, model="different/summarizer")
            audit = json.loads((Path(root)/guide.source['response_record']).read_text())
        self.assertFalse(guide.reusable)
        self.assertIsNone(call)
        self.assertEqual(client.calls, [])
        self.assertEqual(audit['reason'], 'opaque_reasoning_requires_original_model')

    def test_native_redacted_thinking_preserves_block_order_and_signatures(self):
        blocks = [{"type": "thinking", "thinking": "", "signature": "s1"},
                  {"type": "redacted_thinking", "data": "ciphertext"},
                  {"type": "text", "text": "Partial result."}]
        outcome = interrupted({"role": "assistant", "content": blocks})
        client = Client()
        with TemporaryDirectory() as root:
            guide, _ = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client,
                                                     root=root, reasoning_context=None)
        self.assertTrue(guide.reusable)
        self.assertEqual(client.calls[0][0].messages[-2]['content'], blocks)
        self.assertIsNone(client.calls[0][2].context)

    def test_different_summarizer_gets_readable_progress_without_opaque_blocks(self):
        outcome = interrupted({"role": "assistant", "content": "Readable result.",
            "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque-secret"}]})
        client = Client()
        with TemporaryDirectory() as root:
            guide, _ = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client,
                                                     root=root, model="different/summarizer")
        self.assertTrue(guide.reusable)
        request = client.calls[0][0]
        self.assertIsNone(request.messages)
        self.assertIn('Readable result.', request.prompt)
        self.assertNotIn('opaque-secret', request.prompt)

    def test_empty_progress_still_makes_no_call(self):
        client = Client()
        with TemporaryDirectory() as root:
            guide, call = recover_truncated_exploration(THEORY, SOURCE,
                [interrupted({"role": "assistant", "content": ""})], 100, client, root=root)
        self.assertFalse(guide.reusable)
        self.assertIsNone(call)
        self.assertEqual(client.calls, [])

    def test_partial_answer_is_usable_source_and_bad_summaries_stay_failed(self):
        outcome = interrupted({"role": "assistant", "content": "A partial observation."})
        for kwargs in ({"finish": "length"}, {"tokens": None}, {"tokens": 5000},
                       {"text": " "}):
            with self.subTest(kwargs=kwargs), TemporaryDirectory() as root:
                client = Client(**kwargs)
                guide, _ = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client, root=root)
                self.assertFalse(guide.reusable)
                self.assertEqual(len(client.calls), 1)

    def test_guide_length_target_is_soft_and_actual_length_is_recorded(self):
        outcome = interrupted({"role": "assistant", "content": "A partial observation."})
        with TemporaryDirectory() as root:
            guide, _ = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100,
                Client(text="A long summary. "*200), root=root)
        self.assertTrue(guide.reusable)
        self.assertTrue(guide.source["target_is_soft"])
        self.assertGreater(guide.source["guide_tokens"], 100)

    def test_visible_partial_content_is_retained_alongside_opaque_reasoning(self):
        outcome = interrupted({"role": "assistant", "reasoning_details": [
            {"type": "reasoning.encrypted", "data": "opaque"}]})
        completion = replace(outcome.completion, content="A visible partial result.")
        outcome = replace(outcome, attempts=(RequestAttempt("now", 1, completion),))
        client = Client()
        with TemporaryDirectory() as root:
            guide, _ = recover_truncated_exploration(THEORY, SOURCE, [outcome], 100, client, root=root)
        self.assertTrue(guide.reusable)
        self.assertIn("A visible partial result.", client.calls[0][0].prompt)

    def test_transport_failures_and_wrong_theories_are_not_recovered(self):
        outcome = interrupted({"role": "assistant", "reasoning": "Progress."})
        client = Client()
        with TemporaryDirectory() as root:
            for source, call in ((replace(SOURCE, theory="different"), outcome),
                                 (SOURCE, replace(outcome, status="failed")),
                                 (replace(SOURCE, finish_reason="stop"), outcome)):
                with self.assertRaises(ValueError):
                    recover_truncated_exploration(THEORY, source, [call], 100, client, root=root)
        self.assertEqual(client.calls, [])
