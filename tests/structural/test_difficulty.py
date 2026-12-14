"""Question difficulty estimates use checked proofs and exact finite models."""

import unittest
from unittest import TestCase
from unittest.mock import patch

from equational.certification.certifier import CertificationSettings, Certifier
from equational.questions.characterization.difficulty import (
    annotate_difficulty,
    annotate_witness_difficulty,
)
from equational.questions.question_objects import Candidate, Question
from equational.certification.evidence import EntailmentCheck
from equational.questions.exam_generation import ExamSettings
from equational.questions.selection.exam_selection import meets_difficulty_threshold
from equational.questions.selection.nontrivial import certify_nontrivial_candidate
from equational.semantics.solver_outcomes import SolverUnknown
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


THEORY = Theory("idempotent", (parse_identity("x*x=x"),))


class DifficultyTests(TestCase):
    def test_cached_large_witness_does_not_hide_small_countermodel(self):
        candidate = Candidate("basic", "commutativity", "identity", parse_identity("x*y=y*x"))
        evidence = EntailmentCheck(THEORY.axioms, candidate.claim, "refuted", "shared_countermodel",
                                  countermodel=((0, 0, 0), (1, 1, 1), (2, 2, 2)))
        checker = Certifier()
        checker.context.remember(evidence)
        question = Question(candidate, checker.check(THEORY.axioms, candidate.claim))
        self.assertEqual(len(question.evidence.countermodel), 3)
        annotated, = annotate_witness_difficulty((question,), min_countermodel_size=3)
        difficulty = annotated.provenance["difficulty"]
        self.assertEqual(difficulty["countermodel_size"], 3)
        self.assertEqual(difficulty["smallest_countermodel_size"], 2)
        self.assertEqual(difficulty["status"], "below_threshold")
        self.assertFalse(meets_difficulty_threshold(annotated, ExamSettings()))
        result, status = certify_nontrivial_candidate(
            THEORY, candidate, checker, {}, evidence, min_countermodel_size=3)
        self.assertIsNone(result)
        self.assertEqual(status, "elementary_countermodel")
        allowed, = annotate_witness_difficulty((question,), min_countermodel_size=2)
        self.assertTrue(meets_difficulty_threshold(allowed, ExamSettings(min_countermodel_size=2)))

    def test_negative_threshold_records_certified_lower_bound(self):
        theory = Theory("commutative-idempotent", (parse_identity("x*x=x"), parse_identity("x*y=y*x")))
        candidate = Candidate("basic", "associativity", "identity", parse_identity("(x*y)*z=x*(y*z)"))
        evidence = Certifier().check(theory.axioms, candidate.claim, countermodel_only=True)
        question = Question(candidate, evidence)
        passing, = annotate_witness_difficulty((question,), min_countermodel_size=3)
        self.assertEqual(passing.provenance["difficulty"]["countermodel_size_lower_bound"], 3)
        self.assertEqual(passing.provenance["difficulty"]["excluded_countermodel_sizes"], [2])
        self.assertTrue(meets_difficulty_threshold(passing, ExamSettings()))
        failing, = annotate_witness_difficulty((question,), min_countermodel_size=4)
        self.assertEqual(failing.provenance["difficulty"]["smallest_countermodel_size"], 3)
        self.assertFalse(meets_difficulty_threshold(failing, ExamSettings(min_countermodel_size=4)))

    def test_unknown_countermodel_exclusion_cannot_pass_difficulty(self):
        candidate = Candidate("basic", "commutativity", "identity", parse_identity("x*y=y*x"))
        evidence = Certifier().check(THEORY.axioms, candidate.claim, countermodel_only=True)
        with patch("equational.questions.characterization.difficulty.elementary_countermodel",
                   side_effect=SolverUnknown("finite check", "timeout")):
            question, = annotate_witness_difficulty((Question(candidate, evidence),), min_countermodel_size=5)
        self.assertEqual(question.provenance["difficulty"]["status"], "unresolved")
        self.assertFalse(meets_difficulty_threshold(question, ExamSettings(min_countermodel_size=5)))

    def test_positive_selection_metric_certifies_a_rewrite_lower_bound(self):
        claim = parse_identity("((x*x)*(y*y))*(z*z)=(x*y)*z")
        candidate = Candidate("equational", "test", "identity", claim)
        evidence = Certifier(CertificationSettings(proof_seconds=.1)).check(
            THEORY.axioms, claim)
        question, = annotate_witness_difficulty(
            (Question(candidate, evidence),), min_rewrite_steps=3,
            rewrite_seconds=1)
        estimate = question.provenance["difficulty"]
        self.assertEqual(estimate["status"], "certified_lower_bound")
        self.assertEqual(estimate["rewrite_steps_lower_bound"], 3)

    def test_positive_selection_metric_rejects_a_short_checked_proof(self):
        claim = parse_identity("x*x=x")
        candidate = Candidate("equational", "test", "identity", claim)
        evidence = Certifier(CertificationSettings(proof_seconds=.1)).check(
            THEORY.axioms, claim)
        question, = annotate_witness_difficulty(
            (Question(candidate, evidence),), min_rewrite_steps=3)
        estimate = question.provenance["difficulty"]
        self.assertEqual(estimate["status"], "below_threshold")
        self.assertIsNone(estimate["rewrite_steps_lower_bound"])

    def test_positive_estimate_records_checked_rewrite_witness_length(self):
        claim = parse_identity("(x*x)*(x*x)=x")
        candidate = Candidate("equational", "test", "identity", claim)
        evidence = Certifier(CertificationSettings(proof_seconds=.1)).check(THEORY.axioms, claim)
        question, = annotate_difficulty(THEORY, (Question(candidate, evidence),), max_carrier_size=2)
        estimate = question.provenance["difficulty"]
        self.assertEqual(estimate["kind"], "rewrite_proof")
        self.assertEqual(estimate["rewrite_steps"], len(evidence.proof.steps))
        self.assertIn("not a certified minimum", estimate["interpretation"])

    def test_negative_estimate_counts_exact_nonisomorphic_countermodels(self):
        claim = parse_identity("x*y=y*x")
        candidate = Candidate("basic", "commutativity", "commutativity", claim)
        evidence = Certifier(CertificationSettings(max_carrier_size=3)).check(THEORY.axioms, claim)
        question, = annotate_difficulty(THEORY, (Question(candidate, evidence),), max_carrier_size=2)
        estimate = question.provenance["difficulty"]
        self.assertEqual(estimate["kind"], "finite_countermodel_rarity")
        self.assertEqual(estimate["smallest_countermodel_size"], 2)
        self.assertGreater(estimate["nonisomorphic_models_checked"], 0)
        self.assertGreater(estimate["nonisomorphic_countermodels"], 0)
        self.assertGreaterEqual(estimate["models_per_countermodel"], 1)

    def test_model_spaces_are_reused_for_the_same_premises(self):
        claims = (parse_identity("x*y=y*x"), parse_identity("(x*y)*z=x*(y*z)"))
        questions = tuple(Question(Candidate("basic", "test", "test", claim),
                                   Certifier(CertificationSettings(max_carrier_size=3)).check(
                                       THEORY.axioms, claim)) for claim in claims)
        calls = []

        def enumerate_once(premises, **settings):
            calls.append((premises, settings))
            return ()

        annotated = annotate_difficulty(
            THEORY, questions, max_carrier_size=2, enumerate_models=enumerate_once)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(q.provenance["difficulty"]["status"]
                            == "no_countermodel_within_bound" for q in annotated))


if __name__ == "__main__":
    unittest.main()
