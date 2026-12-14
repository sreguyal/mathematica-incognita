from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.exploration.artifacts import ExplorationArtifact
from equational.exploration.compression import compress_guide
from equational.inference.openrouter import OpenRouterCompletion, OpenRouterUsage
from equational.inference.tokens import count_tokens
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


THEORY = Theory("test", (parse_identity("x*x=x"),))
SOURCE = ExplorationArtifact(
    notes="Squares are fixed. No commutativity is claimed.\n" * 150,
    theory=THEORY.text,
    objective="structural_exploration",
    prompt="Study the theory.",
    model="test/model",
    settings={"policy": {"max_tokens": 30000, "reasoning": "medium"}},
    origin={},
    status="succeeded",
    finish_reason="stop",
    usage=(),
)


class Client:
    def __init__(self, *, finish="stop", tokens=40, text="Squares are fixed."):
        self.finish, self.tokens, self.text = finish, tokens, text
        self.requests = []

    def complete(self, request, *, model, reasoning=None, on_response=None):
        self.requests.append((request, reasoning))
        if on_response:
            on_response({"id": "mock", "content": self.text})
        return OpenRouterCompletion(
            request, model, model, "test", self.text, self.finish, "test",
            OpenRouterUsage(prompt_tokens=50, completion_tokens=self.tokens,
                            reasoning_tokens=0, cost=.001),
        )


class CompressionTests(unittest.TestCase):
    def test_notes_at_or_below_target_pass_through_with_audit(self):
        source = replace(SOURCE, notes="Squares are fixed.\nNo commutativity is claimed.\n")
        tokens = count_tokens(source.notes)
        for limit in (tokens, tokens + 1):
            with self.subTest(limit=limit), TemporaryDirectory() as directory:
                client = Client()
                guide, call = compress_guide(THEORY, source, limit, client, root=directory)
                record = json.loads((Path(directory) / guide.source["response_record"]).read_text())
                self.assertEqual(guide.notes, source.notes)
                self.assertEqual(guide.kind, "uncompressed")
                self.assertTrue(guide.reusable)
                self.assertIsNone(call)
                self.assertEqual(client.requests, [])
                self.assertEqual(record["status"], "skipped")
                self.assertEqual(record["reason"], "source_within_target")
                self.assertEqual(record["target_tokens"], limit)

    def test_incomplete_empty_unmetered_or_over_budget_outputs_are_not_used(self):
        for kwargs in ({"finish": "length"}, {"text": " "}, {"tokens": None}, {"tokens": 4097}):
            with self.subTest(kwargs=kwargs), TemporaryDirectory() as directory:
                guide, _ = compress_guide(THEORY, SOURCE, 1000, Client(**kwargs), root=directory)
                self.assertFalse(guide.reusable)

    def test_default_target_prompt_has_completion_safety_margin(self):
        client = Client(tokens=1012)
        with TemporaryDirectory() as directory:
            guide, call = compress_guide(THEORY, SOURCE, 1000, client, root=directory)
        self.assertTrue(guide.reusable)
        self.assertEqual(call.request.output_budget.limit, 4096)
        self.assertEqual(client.requests[0][1].effort.value, "low")
        self.assertIn("approximately 1000 tokens", call.request.prompt)

    def test_wrong_theory_fails_before_calls(self):
        client = Client()
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "different theory"):
            compress_guide(Theory("other", (parse_identity("x*y=y*x"),)), SOURCE,
                           1000, client, root=directory)
        self.assertEqual(client.requests, [])


if __name__ == "__main__":
    unittest.main()
