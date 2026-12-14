from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.evaluation.receiver import evaluate_question
from equational.exploration.guides import Guide
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind
from tests.structural.test_structural import FakeClient, fixture


class ReceiverTests(unittest.TestCase):
    def test_truncation_stays_incorrect_without_a_followup_request(self):
        exam = fixture()

        class TruncatedClient(FakeClient):
            def complete(self, request, **kwargs):
                completion = super().complete(request, **kwargs)
                return replace(completion, content='{"answer":"follows"}', finish_reason='length')

        for guide in (None, Guide('model', exam.theory.id, 0, 'Some notes.')):
            with self.subTest(guided=guide is not None), TemporaryDirectory() as directory:
                client = TruncatedClient((exam,))
                row, calls = evaluate_question(exam, 0, guide, 'model', ModelPolicy(),
                    client=client, root=Path(directory))
                self.assertEqual(len(client.calls), 1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(client.calls[0][1].kind,
                    RequestKind.BASELINE_ANSWER if guide is None else RequestKind.ASSISTED_ANSWER)
                self.assertEqual(row['status'], 'truncated')
                self.assertFalse(row['correct'])
                self.assertIsNone(row['prediction'])
                self.assertEqual(row['budget']['completion_limit'], 10000)

    def test_answer_prefix_retains_format_diagnostic(self):
        exam = fixture()

        class AnswerClient(FakeClient):
            def complete(self, request, **kwargs):
                return replace(super().complete(request, **kwargs),
                               content='{"answer":"follows"} Explanation')

        with TemporaryDirectory() as directory:
            row, _ = evaluate_question(exam, 0, None, 'model', ModelPolicy(),
                client=AnswerClient((exam,)), root=Path(directory))
        self.assertEqual(row['status'], 'valid')
        self.assertEqual(row['prediction'], 'follows')
        self.assertFalse(row['original']['strict_format_valid'])
