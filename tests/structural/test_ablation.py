from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from equational.certification.certifier import Certifier
from equational.questions.exam_generation import ExamSettings
from equational.questions.question_objects import Candidate, Question
from equational.questions.question_types.axiom_ablation import write_axiom_ablation_candidates
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory
from tests.structural.test_structural import SETTINGS, fixture


def mining_result(questions=()):
    return SimpleNamespace(questions=questions, candidate_count=len(questions),
                           seeds_explored=1, states_explored=1, state_limit_reached=False)


class AblationTests(unittest.TestCase):
    def test_only_plain_basic_and_equational_positives_enter_the_ablation_pool(self):
        exam = fixture(True)
        plain = replace(exam.questions[0],
                        candidate=replace(exam.questions[0].candidate, family="equational"))
        negative = replace(exam.questions[1],
                           candidate=replace(exam.questions[1].candidate, family="equational"))
        derived = exam.questions[2]
        expanded = replace(derived.candidate, claim=derived.candidate.expanded, definitions=())
        basic_candidate = Candidate("basic", "original:right_alternativity", "right_alternativity",
                                    parse_identity("(x*y)*y=x*(y*y)"))
        basic = Question(basic_candidate, Certifier(SETTINGS).check(
            exam.theory.axioms, basic_candidate.expanded))
        self.assertEqual(basic.answer, "follows")
        sources = (
            plain, basic, negative, exam.questions[1], derived, exam.questions[4],
            replace(derived, candidate=replace(derived.candidate, family="equational")),
            replace(derived, candidate=replace(derived.candidate, family="basic")),
            replace(derived, candidate=expanded),
        )
        with patch("equational.questions.question_types.axiom_ablation.theorem_questions",
                   return_value=mining_result()):
            candidates, _ = write_axiom_ablation_candidates(
                exam.theory, sources, settings=ExamSettings())
        self.assertEqual(len(candidates), 4)
        self.assertEqual({(c.claim, c.omitted_axioms) for c in candidates},
                         {(q.candidate.claim, (omitted,)) for q in (plain, basic)
                          for omitted in (1, 2)})
        for candidate in candidates:
            self.assertFalse(candidate.definitions)
            self.assertFalse(candidate.assumptions)
            self.assertNotIn("Define", candidate.text)

    def test_full_and_retained_consequences_are_rechecked_under_every_omission(self):
        theory = Theory("ablation", (parse_identity("x*x=x"), parse_identity("x*y=y*x")))
        checker = Certifier(SETTINGS)
        claim = parse_identity("x*(y*y)=y*x")
        full = Question(Candidate("equational", "full", "identity", claim),
                        checker.check(theory.axioms, claim))
        retained_claim = parse_identity("x*(y*y)=x*y")

        def mine(premises, **kwargs):
            evidence = checker.check(premises, retained_claim)
            return mining_result((evidence,)) if evidence.status == "proved" else mining_result()

        with patch("equational.questions.question_types.axiom_ablation.theorem_questions", side_effect=mine):
            candidates, _ = write_axiom_ablation_candidates(
                theory, (full,), settings=ExamSettings())
        self.assertEqual(len(candidates), 4)
        outcomes = {}
        for candidate in candidates:
            self.assertFalse(candidate.definitions)
            self.assertFalse(candidate.assumptions)
            self.assertEqual(checker.check(theory.axioms, candidate.expanded).status, "proved")
            result = checker.check(candidate.premises(theory), candidate.expanded)
            outcomes.setdefault(candidate.claim, set()).add(result.status)
        self.assertEqual(outcomes[claim], {"refuted"})
        self.assertEqual(outcomes[retained_claim], {"proved", "refuted"})


if __name__ == "__main__":
    unittest.main()
