from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
import unittest
from unittest.mock import patch

from equational.evaluation.prompts import answer_prompt
from equational.inference.openrouter import OpenRouterError
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind
from equational.questions.exam_serialization import read_exam_bank, write_exam_bank
from equational.theories.difficulty_screen import screen_exam_bank
from tests.structural.test_structural import FakeClient, fixture


class DifficultyScreenTests(unittest.TestCase):
    def test_default_minimum_skips_short_exams_without_constructing_client(self):
        exam = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_exam_bank(root / "bank", (exam,))
            with patch("equational.theories.difficulty_screen.OpenRouterClient.from_env") as factory:
                report = screen_exam_bank(source, output=root / "screen")
            selected, _ = read_exam_bank(root / "screen" / "selected-bank.json")
        factory.assert_not_called()
        self.assertEqual(report["plan"]["minimum_questions"], 32)
        self.assertEqual(report["rows"][0]["status"], "too_few_questions")
        self.assertFalse(report["rows"][0]["qualifies"])
        self.assertEqual(report["rows"][0]["submitted"], 0)
        self.assertEqual(report["predictions"], [])
        self.assertEqual(selected, ())

    def test_minimum_is_inclusive_and_short_exams_make_no_calls_in_mixed_bank(self):
        short = replace(fixture(), questions=fixture().questions[:5])
        eligible = fixture(True)
        client = FakeClient((short, eligible))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_exam_bank(root / "bank", (short, eligible))
            report = screen_exam_bank(source, output=root / "screen", client=client,
                                      minimum_questions=6)
        self.assertEqual(report["rows"][0]["status"], "too_few_questions")
        self.assertEqual(report["rows"][1]["status"], "completed")
        self.assertEqual(len(client.calls), 6)
        self.assertTrue(all(row["theory_id"] == eligible.theory.id for row in report["predictions"]))

    def test_keeps_difficult_exams_unchanged_with_unprompted_api_cap(self):
        exam = fixture()
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_exam_bank(root / "bank", (exam,), source={"example": "source"})
            report = screen_exam_bank(source, output=root / "screen", client=client, minimum_questions=1)
            selected, bank = read_exam_bank(root / "screen" / "selected-bank.json")
            original = json.loads(source.read_text())
            saved = json.loads((root / "screen" / "summary.json").read_text())
        self.assertEqual(report, saved)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["qualifying_theory_ids"], [exam.theory.id])
        self.assertEqual(report["rows"][0]["accuracy"], .5)
        self.assertTrue(report["receiver_budget_audit"]["verified"])
        self.assertEqual(report["usage"]["attempts"], len(exam.questions))
        self.assertEqual(selected, (exam,))
        self.assertEqual(bank["source"], original["source"])
        self.assertEqual(bank["exams"], original["exams"])
        self.assertEqual(bank["difficulty_screen"]["source_bank_id"], original["bank_id"])
        self.assertNotEqual(bank["bank_id"], original["bank_id"])
        for model, request, reasoning in client.calls:
            self.assertEqual(model, "openai/gpt-5.6-sol")
            self.assertEqual(request.kind, RequestKind.BASELINE_ANSWER)
            self.assertEqual(request.output_budget.limit, 2000)
            self.assertEqual(reasoning.effort.value, "medium")
            self.assertIn(request.prompt, [answer_prompt(exam.theory, q.candidate) for q in exam.questions])

    def test_early_stop_reserves_pending_answers_under_one_global_cap(self):
        exams = (fixture(), fixture(True))

        class CorrectClient(FakeClient):
            def __init__(self):
                super().__init__(exams)
                self.lock, self.barrier = Lock(), Barrier(3)
                self.active = self.peak = self.started = 0

            def complete(self, request, **kwargs):
                with self.lock:
                    self.active += 1
                    self.started += 1
                    self.peak = max(self.peak, self.active)
                    first_wave = self.started <= 3
                try:
                    if first_wave:
                        self.barrier.wait(timeout=5)
                    completion = super().complete(request, **kwargs)
                    question = next(q for exam in exams for q in exam.questions
                                    if request.prompt == answer_prompt(exam.theory, q.candidate))
                    return replace(completion, content=json.dumps({"answer": question.answer}))
                finally:
                    with self.lock:
                        self.active -= 1

        client = CorrectClient()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_exam_bank(root / "bank", exams)
            report = screen_exam_bank(source, output=root / "screen", client=client, minimum_questions=1,
                                      policy=ModelPolicy(max_tokens=2000, concurrency=3))
            selected, _ = read_exam_bank(root / "screen" / "selected-bank.json")
        self.assertEqual(client.peak, 3)
        self.assertEqual(len(client.calls), 8)
        self.assertEqual(selected, ())
        for row in report["rows"]:
            self.assertEqual(row["status"], "stopped_above_threshold")
            self.assertFalse(row["qualifies"])
            self.assertEqual((row["correct"], row["submitted"], row["unsubmitted"]), (4, 4, 2))
            self.assertEqual(row["inflight"], 0)
            self.assertIsNone(row["accuracy"])
            self.assertEqual(row["accuracy_lower_bound"], 4 / 6)
            self.assertEqual(row["accuracy_upper_bound"], 1)

    def test_exactly_sixty_percent_is_completed_but_not_selected(self):
        exam = replace(fixture(), questions=fixture().questions[:5])
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_exam_bank(root / "bank", (exam,))
            report = screen_exam_bank(source, output=root / "screen", client=client, minimum_questions=1)
        self.assertEqual(len(client.calls), 5)
        self.assertEqual(report["qualifying_theory_ids"], [])
        row = report["rows"][0]
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["accuracy"], .6)
        self.assertFalse(row["qualifies"])

    def test_transport_unknowns_differ_from_invalid_or_truncated_answers(self):
        exam = fixture()

        class UnresolvedClient(FakeClient):
            def complete(self, request, **kwargs):
                raise OpenRouterError("transport unavailable", status_code=400)

        class TruncatedClient(FakeClient):
            def complete(self, request, **kwargs):
                return replace(super().complete(request, **kwargs), finish_reason="length")

        clients = ((UnresolvedClient((exam,)), "unresolved"),
                   (FakeClient((exam,), malformed=True), "invalid"),
                   (TruncatedClient((exam,)), "truncated"))
        for client, outcome in clients:
            with self.subTest(outcome=outcome), TemporaryDirectory() as directory:
                root = Path(directory)
                source = write_exam_bank(root / "bank", (exam,))
                report = screen_exam_bank(source, output=root / "screen", client=client, max_attempts=1, minimum_questions=1)
                selected, _ = read_exam_bank(root / "screen" / "selected-bank.json")
            row = report["rows"][0]
            self.assertEqual(row[outcome], len(exam.questions))
            self.assertEqual(row["accuracy_lower_bound"], 0)
            if outcome == "unresolved":
                self.assertEqual(report["status"], "incomplete")
                self.assertEqual(row["accuracy_upper_bound"], 1)
                self.assertIsNone(row["accuracy"])
                self.assertIsNone(row["qualifies"])
                self.assertEqual(selected, ())
            else:
                self.assertEqual(report["status"], "completed")
                self.assertEqual(row["accuracy_upper_bound"], 0)
                self.assertEqual(row["accuracy"], 0)
                self.assertTrue(row["qualifies"])
                self.assertEqual(selected, (exam,))
