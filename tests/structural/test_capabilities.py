from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.evaluation.receiver import evaluate_question
from equational.evaluation.scoring import score_exam
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.structural import run_experiment
from equational.exploration.guides import Guide
from equational.exploration.session import explore
from equational.exploration.settings import ExplorationSettings
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind
from tests.structural.test_structural import FakeClient, fixture


class CapabilityTests(unittest.TestCase):
    def test_one_sided_basic_section_scores_with_equational_offset(self):
        for answer in ("follows", "does_not_follow"):
            for include_baseline in (True, False):
                with self.subTest(answer=answer, include_baseline=include_baseline):
                    original = fixture()
                    questions = tuple(
                        replace(q, candidate=replace(q.candidate, family="equational",
                            claim=q.candidate.expanded, definitions=(), category_tag=None))
                        if q.candidate.family == "derived_structure" or
                        (q.candidate.family == "basic" and q.answer != answer) else q
                        for q in original.questions)
                    exam = replace(original, questions=questions,
                                   families=("basic", "equational", "assumptions"))
                    guide = Guide("author", exam.theory.id, 0, "Notes.")
                    with TemporaryDirectory() as directory:
                        report = run_experiment((exam,), explorers={}, receivers={"receiver": ModelPolicy()},
                            protocol=Protocol(repetitions=1, guide_pairing="all", plots=False,
                                              include_baseline=include_baseline),
                            guides=(guide,), client=FakeClient((exam,)),
                            output=Path(directory)/"run", bank_id="test")
                    theory = report["cells"][0]["theories"][0]
                    self.assertEqual(theory["assisted_accuracy"], 1)
                    self.assertEqual(theory["baseline_accuracy"], .5 if include_baseline else None)
                    absent_track = "refutation" if answer == "follows" else "deduction"
                    absent_label = "does_not_follow" if answer == "follows" else "follows"
                    empty = theory["assisted_profile"]["tracks"][absent_track]["subjects"]["basic"]
                    self.assertEqual(empty["answers"], 0)
                    self.assertIsNone(empty["accuracy"])
                    self.assertIsNone(empty["completion_rate"])
                    self.assertEqual(theory["families"]["basic"]["by_label"][absent_label],
                                     {"baseline": None, "assisted": None})
                    self.assertEqual(report["constant_label_baseline"],
                                     {"always_follows": .5, "always_does_not_follow": .5})

    def test_raw_scores_with_unequal_subject_sizes_and_optional_basics(self):
        exam = fixture()
        # Four basic questions and two assumption questions: getting only the
        # basic questions right must score 4/6, not the family average of 1/2.
        questions = tuple(
            replace(q, candidate=replace(q.candidate, family="basic"))
            if q.candidate.family == "derived_structure" else q
            for q in exam.questions
        )
        exam = replace(exam, questions=questions, families=("basic", "assumptions"))
        other = fixture(True)
        other = replace(other,
            questions=tuple(q for q in other.questions if q.candidate.family == "assumptions"),
            families=("assumptions",))

        class SubjectClient(FakeClient):
            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                if request.kind is RequestKind.ASSISTED_ANSWER:
                    question = next(q for e in self.exams for q in e.questions
                                    if request.prompt.endswith("\n\nQuestion:\n" + q.candidate.text))
                    answer = question.answer
                    if question.candidate.family != "basic":
                        answer = "does_not_follow" if answer == "follows" else "follows"
                    return replace(result, content='{"answer":"' + answer + '"}')
                return result

        exams = (exam, other)
        guides = tuple(Guide("author", e.theory.id, 0, "Notes.") for e in exams)
        with TemporaryDirectory() as directory:
            report = run_experiment(exams, explorers={}, receivers={"receiver": ModelPolicy()},
                protocol=Protocol(repetitions=1, guide_pairing="all", plots=False), guides=guides, client=SubjectClient(exams),
                output=Path(directory)/"run", bank_id="test")
        cell = report["cells"][0]
        theory = cell["theories"][0]
        self.assertAlmostEqual(theory["assisted_accuracy"], 4/6)
        self.assertAlmostEqual(theory["gain"], 4/6 - .5)
        self.assertAlmostEqual(theory["assisted_profile"]["accuracy"], 4/6)
        for track in ("deduction", "refutation"):
            self.assertAlmostEqual(theory["tracks"][track]["assisted_accuracy"], 2/3)
        self.assertEqual(set(cell["theories"][1]["families"]), set(other.families))
        self.assertEqual(cell["theories"][1]["assisted_accuracy"], 0)
        self.assertAlmostEqual(cell["assisted_accuracy"], (4/6 + 0)/2)
        self.assertAlmostEqual(report["rows"][0]["assisted_accuracy"], cell["assisted_accuracy"])

    def test_exploration_and_evaluation_can_run_independently(self):
        exam = fixture()
        guide, exploration_calls = explore(exam.theory, "author", ModelPolicy(),
            ExplorationSettings(checker_quota=0), FakeClient(check_count=0))
        self.assertTrue(guide.reusable)
        self.assertEqual(len(exploration_calls), 1)
        client = FakeClient((exam,))
        with TemporaryDirectory() as directory:
            rows = [evaluate_question(exam, index, guide, "receiver", ModelPolicy(),
                        client=client, root=Path(directory))[0]
                    for index in range(len(exam.questions))]
            by_question = {row["question_id"]: row for row in rows}
            profile = score_exam(exam, lambda q: [by_question[q.candidate.id_for(exam.theory)]])
            self.assertEqual(len(list((Path(directory)/"exams"/"audit"/"predictions").glob("*.json"))), len(rows))
            markdown = list((Path(directory)/"exams"/"responses").rglob("*.md"))
            audits = [p for p in (Path(directory)/"exams"/"audit").rglob("*.json")
                      if p.parent.name != "predictions" and ".attempt-" not in p.name]
            self.assertEqual(len(markdown), len(rows))
            self.assertEqual(len(audits), len(rows))
            self.assertTrue(all("Model response" in path.read_text() for path in markdown))
            self.assertFalse((Path(directory)/"report.json").exists())
        self.assertEqual(profile["accuracy"], 1)
        self.assertTrue(all(request.kind is RequestKind.ASSISTED_ANSWER for _, request, _ in client.calls))

    def test_conditions_share_author_and_baseline_but_have_distinct_scores(self):
        exam = fixture()
        free = Guide("author", exam.theory.id, 0, "Full notes.")
        compressed = replace(free, notes="Short notes.", kind="compressed", condition="guide-200")
        self.assertNotEqual(free.id, replace(free, condition="guide-200").id)

        class ConditionClient(FakeClient):
            def complete(self, request, **kwargs):
                result = super().complete(request, **kwargs)
                if request.kind is RequestKind.ASSISTED_ANSWER and "Short notes." in request.prompt:
                    return replace(result, content='{"answer":"follows"}')
                return result

        client = ConditionClient((exam,))
        with TemporaryDirectory() as directory:
            report = run_experiment((exam,), explorers={}, receivers={"receiver": ModelPolicy()},
                protocol=Protocol(repetitions=1, guide_pairing="all", plots=False), guides=(free, compressed), client=client,
                output=Path(directory)/"run", bank_id="test")
            markdown = (Path(directory)/"run"/"report.md").read_text()
        conditions = {row["condition"]: row for row in report["rows"]}
        self.assertEqual({row["author"] for row in report["rows"]}, {"author"})
        self.assertEqual(conditions["free"]["gain"], .5)
        self.assertEqual(conditions["guide-200"]["gain"], 0)
        self.assertEqual(sum(request.kind is RequestKind.BASELINE_ANSWER for _, request, _ in client.calls),
                         len(exam.questions))
        self.assertIn("author (free)", markdown)
        self.assertIn("author (guide-200)", markdown)
