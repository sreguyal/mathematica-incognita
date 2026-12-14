"""Independent hypotheses yield new, replayable candidates for exam selection."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from equational.certification.artifacts import entailment_from_record
from equational.certification.certifier import CertificationSettings, Certifier, OFFLINE_CERTIFICATION
from equational.certification.evidence import EntailmentCheck
from equational.questions.characterization.quality import axiom_instance
from equational.questions.question_objects import Candidate
from equational.questions.question_types.basic_assumption import write_basic_assumption_questions
from equational.questions.question_types.assumption import (
    AssumptionSettings, propose_assumptions, write_assumption_questions,
)
from equational.questions.selection.nontrivial import certify_nontrivial_candidate, merge_candidate
from equational.syntax.axioms import axioms
from equational.syntax.formulas import collect_vars, identity_equivalence_key, term_node_count
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory
from equational.theories.properties import BINARY_PROPERTIES


THEORY = Theory("assumption-test", (parse_identity("(x*x)*y=y*(y*x)"),
                                   parse_identity("(x*y)*z=x*(z*y)")))


@lru_cache(None)
def generated():
    checker = Certifier(CertificationSettings(max_carrier_size=4, solver_timeout_ms=100))
    return write_assumption_questions(THEORY, checker)


class AssumptionTests(TestCase):
    def test_single_positive_survives_without_a_negative_under_its_hypothesis(self):
        checker = Certifier(CertificationSettings(max_carrier_size=3, solver_timeout_ms=100))
        hypothesis = identity_equivalence_key(BINARY_PROPERTIES["idempotence"])
        claim = BINARY_PROPERTIES["commutativity"]
        evidence = checker.check(THEORY.axioms + axioms((hypothesis,), "H"), claim)
        self.assertEqual(evidence.status, "proved")
        mined = SimpleNamespace(questions=(evidence,), candidate_count=1, states_explored=0,
                                state_limit_reached=False)
        # One real, certified consequence suffices even when all its false
        # mutations have elementary countermodels and are therefore ineligible.
        with patch("equational.questions.question_types.assumption.theorem_questions", return_value=mined):
            questions, diagnostics = write_assumption_questions(
                THEORY, checker, hypotheses=(hypothesis,))
        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].answer, "follows")
        self.assertEqual(questions[0].candidate.claim, claim)
        self.assertEqual(diagnostics["hypotheses"][0]["status"], "qualified")
        self.assertEqual(diagnostics["selected_questions"], 1)

    def test_all_named_properties_use_equational_mining_on_theory_five(self):
        checker = Certifier(OFFLINE_CERTIFICATION)
        questions, diagnostics = write_basic_assumption_questions(
            THEORY, checker, settings=AssumptionSettings(rewrite_states=12000))
        self.assertEqual({row["property"] for row in diagnostics["hypotheses"]},
                         set(BINARY_PROPERTIES))
        self.assertEqual(diagnostics["proposed"], 8)
        positives = [q for q in questions if q.answer == "follows"]
        self.assertTrue(positives)
        for q in questions:
            self.assertFalse(q.candidate.definitions)
            self.assertIn(q.candidate.template, ("mixed_rewrite", "identity_mutation"))
        for q in positives:
            self.assertEqual(q.evidence.premises, q.candidate.premises(THEORY))
            self.assertIn("H1", q.evidence.proof.rule_ids)
            for key, premises in (("base_countermodel", THEORY.axioms),
                                  ("hypothesis_only_countermodel", axioms(q.candidate.assumptions, "H"))):
                countermodel = entailment_from_record(q.provenance[key])
                self.assertEqual(countermodel.status, "refuted")
                self.assertEqual(countermodel.premises, premises)
                self.assertEqual(countermodel.conclusion, q.candidate.expanded)

    def test_fixed_assumptions_require_new_consequences(self):
        theory = Theory("idempotent", (parse_identity("x*x=x"),))
        checker = Certifier(CertificationSettings(max_carrier_size=3, solver_timeout_ms=100))
        cases = (
            ("(x*x)*(y*y)=x*y", "base_alone_or_relevance_unresolved"),
            ("(x*x)*(y*y)=y*x", "eligible"),
            ("(x*y)*(z*w)=(y*x)*(w*z)", "assumptions_alone_or_relevance_unresolved"),
        )
        for claim, expected in cases:
            with self.subTest(claim=claim):
                candidate = Candidate("assumptions", "commutativity", "mixed_rewrite",
                                      parse_identity(claim), assumptions=(BINARY_PROPERTIES["commutativity"],))
                question, status = certify_nontrivial_candidate(theory, candidate, checker, {})
                self.assertEqual(status, expected)
                self.assertEqual(question is not None, expected == "eligible")

    def test_fixed_assumptions_reject_unresolved_base_relevance(self):
        theory = Theory("idempotent", (parse_identity("x*x=x"),))
        candidate = Candidate("assumptions", "commutativity", "mixed_rewrite",
                              parse_identity("(x*x)*(y*y)=y*x"), assumptions=(BINARY_PROPERTIES["commutativity"],))
        checker = Certifier(CertificationSettings(max_carrier_size=3, solver_timeout_ms=100))
        check = checker.check

        def unresolved_base(premises, conclusion, **kwargs):
            if premises == theory.axioms and conclusion == candidate.expanded:
                return EntailmentCheck(premises, conclusion, "unresolved", "test", detail="timeout")
            return check(premises, conclusion, **kwargs)

        with patch.object(checker, "check", side_effect=unresolved_base):
            question, status = certify_nontrivial_candidate(theory, candidate, checker, {})
        self.assertIsNone(question)
        self.assertEqual(status, "base_alone_or_relevance_unresolved")

    def test_fixed_assumptions_reject_extensions_with_only_singleton_models(self):
        theory = Theory("left-projection", (parse_identity("x*y=x"),))
        candidate = Candidate("assumptions", "commutativity", "mixed_rewrite",
                              parse_identity("(x*y)*z=x*(y*z)"), assumptions=(BINARY_PROPERTIES["commutativity"],))
        checker = Certifier(CertificationSettings(max_carrier_size=3, solver_timeout_ms=100))
        question, status = certify_nontrivial_candidate(theory, candidate, checker, {})
        self.assertIsNone(question)
        self.assertEqual(status, "nontrivial_branch_not_certified")

    def test_short_proposals_are_regular_distinct_and_not_axiom_instances(self):
        proposals = propose_assumptions(THEORY)
        self.assertEqual(proposals, propose_assumptions(THEORY))
        self.assertEqual(len(proposals), len({identity_equivalence_key(h) for h in proposals}))
        for h in proposals:
            self.assertEqual(collect_vars(h[1]), collect_vars(h[2]))
            self.assertLessEqual(max(term_node_count(t) for t in h[1:]), 5)
            self.assertIsNone(axiom_instance(THEORY.axioms, h))

    def test_generated_questions_certify_both_ingredients(self):
        questions, diagnostics = generated()
        self.assertTrue(questions)
        self.assertEqual({q.answer for q in questions}, {"follows", "does_not_follow"})
        self.assertEqual(len(questions), len({q.candidate.key for q in questions}))
        groups = defaultdict(list)
        for q in questions:
            self.assertEqual(len(q.candidate.assumptions), 1)
            self.assertEqual(q.evidence.premises, q.candidate.premises(THEORY))
            groups[q.candidate.assumptions].append(q)
            if q.track == "deduction":
                self.assertIn("H1", q.evidence.proof.rule_ids)
                self.assertTrue(any(r != "H1" for r in q.evidence.proof.rule_ids))
                base = entailment_from_record(q.provenance["base_countermodel"])
                alone = entailment_from_record(q.provenance["hypothesis_only_countermodel"])
                self.assertEqual(base.status, "refuted")
                self.assertEqual(alone.status, "refuted")
                self.assertEqual(base.premises, THEORY.axioms)
                self.assertEqual(alone.premises, axioms(q.candidate.assumptions, "H"))
                self.assertEqual(base.conclusion, q.candidate.claim)
                self.assertEqual(alone.conclusion, q.candidate.claim)
            else:
                self.assertIsNotNone(q.evidence.countermodel)
        self.assertLessEqual(len(groups), AssumptionSettings().max_hypotheses)
        self.assertEqual(len(diagnostics["selected_hypotheses"]), len(groups))
        for row in diagnostics["hypotheses"]:
            if row["id"] in diagnostics["selected_hypotheses"]:
                self.assertEqual(entailment_from_record(row["independence"]).status, "refuted")
                self.assertEqual(entailment_from_record(row["nontrivial_extension"]).status, "refuted")

    def test_merging_preserves_assumption_provenance_on_insert_and_duplicates(self):
        questions, _ = generated()
        for question in questions:
            original = deepcopy(question.provenance)
            bare = replace(question, provenance={})
            for order in ((question,), (bare, question), (question, bare, question)):
                with self.subTest(question=question.candidate.key, merges=len(order)):
                    pool = {}
                    source = {"kind": "assumption_writer"}
                    for incoming in order:
                        merge_candidate(pool, incoming, source)
                    merged, = pool.values()
                    for field, value in original.items():
                        if field != "generation_sources":
                            self.assertEqual(merged.provenance[field], value)
                    self.assertCountEqual(merged.provenance["generation_sources"],
                                          [*original["generation_sources"], source])
                    self.assertEqual(question.provenance, original)

    def test_unresolved_relevance_cannot_qualify_a_hypothesis(self):
        checker = Certifier(CertificationSettings(max_carrier_size=3, solver_timeout_ms=100))
        with patch("equational.questions.question_types.assumption.certify_nontrivial_candidate",
                   return_value=(None, "assumptions_alone_or_relevance_unresolved")):
            questions, diagnostics = write_assumption_questions(
                THEORY, checker, settings=AssumptionSettings(hypothesis_limit=1))
        self.assertFalse(questions)
        self.assertEqual(diagnostics["status"], "no_qualified_hypotheses")

    def test_nonregular_theories_report_unsupported_without_search(self):
        theory = Theory("constant", (parse_identity("x*x=y*y"),))
        with patch("equational.questions.question_types.assumption.theorem_questions",
                   side_effect=AssertionError("unsupported rewrite search")):
            questions, diagnostics = write_assumption_questions(theory, Certifier())
        self.assertFalse(questions)
        self.assertEqual(diagnostics["status"], "nonregular_base_theory_not_supported")
