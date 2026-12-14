"""Question-quality screens, interaction expansion, and trusted certification."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from equational.questions.exam_serialization import read_exam_bank
from equational.questions.exam_serialization import write_exam_bank
from equational.certification.certifier import OFFLINE_CERTIFICATION
from equational.certification.certifier import CertificationSettings
from equational.certification.certifier import Certifier
from equational.certification.certifier import validate_query
from equational.questions.characterization.quality import axiom_instance
from equational.questions.characterization.quality import elementary_countermodel
from equational.questions.question_types import (
    write_basic_candidates,
    write_derived_object_candidates,
    write_interaction_candidates,
)
from equational.questions.writing_utils.structural_library import deduplicate
from equational.questions.question_objects import Candidate
from equational.questions.exam import Exam
from equational.questions.question_objects import Question
from equational.semantics.tables import model_from_table
from equational.semantics.countermodels import find_countermodel
from equational.semantics.solver_outcomes import SolverUnknown
from equational.theories.records import Theory
from equational.syntax.axioms import axioms
from equational.syntax.identities import parse_identity
from equational.syntax.tptp import axioms_to_tptp_problem
from equational.syntax.tptp import formula_to_tptp
from equational.certification.evidence import EntailmentCheck


FAST = CertificationSettings(max_carrier_size=3, solver_timeout_ms=100, proof_seconds=.1)


def candidates():
    unconditional = (
        *write_basic_candidates(),
        *write_derived_object_candidates(),
        *write_interaction_candidates(),
    )
    return deduplicate(unconditional)


def attestation(premises, conclusion, backend="cvc5"):
    problem = axioms_to_tptp_problem(tuple(a.formula for a in premises), formula_to_tptp(conclusion))
    return EntailmentCheck(premises, conclusion, "proved", backend, prover_input=problem,
                           prover_output="unsat" if backend == "cvc5" else "% SZS status Theorem\n")


class QualityTests(unittest.TestCase):
    def test_derived_structure_tags_describe_properties_across_writers(self):
        objects = write_derived_object_candidates()
        interactions = write_interaction_candidates()
        self.assertEqual({c.family for c in (*objects, *interactions)}, {"derived_structure"})
        self.assertEqual({c.category_tag for c in (*objects, *interactions)},
                         {"operation_laws", "preservation", "image_laws"})
        endomorphism = next(c for c in objects if c.template == "endomorphism")
        preservation = next(c for c in interactions if c.template == "preserves_derived_operation")
        self.assertEqual(endomorphism.category_tag, preservation.category_tag)
        self.assertEqual(endomorphism.category_tag, "preservation")
        self.assertEqual(next(c for c in objects if c.template == "idempotent_map").category_tag,
                         "operation_laws")
        self.assertTrue(all(c.category_tag == "image_laws" for c in interactions
                            if c.template != "preserves_derived_operation"))

    def test_derived_objects_include_all_binary_law_families(self):
        templates = {candidate.template for candidate in write_derived_object_candidates()}
        self.assertTrue({"right_alternativity", "left_absorption",
                         "right_absorption", "mediality"} <= templates)

    def test_substituted_axiom_reverse_and_context_are_filtered(self):
        premises = axioms((parse_identity("(x*y)*z=x*(z*y)"),))
        for statement in (
            "((x*x)*y)*z=(x*x)*(z*y)",
            "(x*x)*(z*y)=((x*x)*y)*z",
            "w*(((x*x)*y)*z)=w*((x*x)*(z*y))",
        ):
            with self.subTest(statement=statement):
                self.assertEqual(axiom_instance(premises, parse_identity(statement)), "A1")
        # Two changed contexts require two rewrites, not a single substitution.
        self.assertIsNone(axiom_instance(axioms((parse_identity("x*y=y*x"),)),
                                        parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")))
        self.assertIsNone(axiom_instance(premises, parse_identity("(x*y)*z=x*(y*z)")))

    def test_elementary_models_are_checked_against_all_premises(self):
        regular = axioms((parse_identity("(x*y)*z=x*(z*y)"),))
        result = elementary_countermodel(regular, parse_identity("x*x=y*y"))
        self.assertEqual(result["carrier_size"], 2)
        self.assertFalse(model_from_table(result["table"]).satisfies(parse_identity("x*x=y*y")))
        # The semilattice no longer satisfies the extra constant-square law.
        scoped = regular + axioms((parse_identity("x*x=y*y"),), "H")
        self.assertIsNone(elementary_countermodel(scoped, parse_identity("x*x=y*y")))
        # Projections refute commutativity for idempotent theories, but not after
        # imposing commutativity; constant models cannot refute this identity.
        idem = axioms((parse_identity("x*x=x"),))
        self.assertEqual(elementary_countermodel(idem, parse_identity("x*y=y*x"))["carrier_size"], 2)
        self.assertIsNone(elementary_countermodel(idem + axioms((parse_identity("x*y=y*x"),), "H"),
                                                 parse_identity("x*y=y*x")))

    def test_elementary_filter_finds_counterexample_outside_old_four_tables(self):
        premises = axioms((parse_identity("(x*x)*y=(x*y)*x"),))
        claim = parse_identity("((y*y)*x)*y=(((y*y)*x)*(y*y))*y")
        result = elementary_countermodel(premises, claim, min_countermodel_size=3)
        self.assertEqual(result["carrier_size"], 2)
        model = model_from_table(result["table"])
        self.assertTrue(all(model.satisfies(a.formula) for a in premises))
        self.assertFalse(model.satisfies(claim))
        self.assertIsNone(elementary_countermodel(premises, claim, min_countermodel_size=2))
        full = premises + axioms((parse_identity("(x*x)*y=x*y"),), "B")
        self.assertIsNone(elementary_countermodel(full, claim, min_countermodel_size=3))

    def test_elementary_filter_checks_size_three_when_threshold_is_four(self):
        premises = axioms((parse_identity("x*x=x"), parse_identity("x*y=y*x")))
        claim = parse_identity("(x*y)*z=x*(y*z)")
        self.assertIsNone(elementary_countermodel(premises, claim, min_countermodel_size=3))
        result = elementary_countermodel(premises, claim, min_countermodel_size=4)
        self.assertEqual(result["carrier_size"], 3)
        self.assertFalse(model_from_table(result["table"]).satisfies(claim))

    def test_larger_threshold_requires_definitive_finite_exclusion(self):
        claim = parse_identity("x*y=y*x")
        premises = axioms((claim,))
        target = "equational.questions.characterization.quality.find_countermodel"
        with patch(target, wraps=find_countermodel) as search:
            self.assertIsNone(elementary_countermodel(premises, claim, min_countermodel_size=5))
        self.assertEqual(search.call_args.kwargs["carrier_size"], 4)
        with patch(target, side_effect=SolverUnknown("size four", "timeout")):
            with self.assertRaises(SolverUnknown):
                elementary_countermodel(premises, claim, min_countermodel_size=5)

    def test_interactions_compile_to_the_original_signature_within_bounds(self):
        library = candidates()
        self.assertEqual(library, candidates())
        self.assertEqual(len(library), len({c.key for c in library}))
        for c in library:
            validate_query(axioms(c.assumptions), c.expanded)
        templates = {c.template for c in library if c.family == "derived_structure"}
        self.assertTrue({"preserves_derived_operation", "associative_on_image_inputs",
                         "left_left_commute_on_image", "right_right_commute_on_image",
                         "left_right_commute_on_image"} <= templates)
        target = next(c for c in library if c.family == "derived_structure"
                      and c.topic == "preserves_derived_operation:square:repeat_left")
        self.assertEqual(target.expanded, parse_identity(
            "(x*(x*y))*(x*(x*y))=(x*x)*((x*x)*(y*y))"))
        for template, statement in (
            ("left_left_commute_on_image", "y*(z*(x*x))=z*(y*(x*x))"),
            ("right_right_commute_on_image", "((x*x)*z)*y=((x*x)*y)*z"),
            ("left_right_commute_on_image", "y*((x*x)*z)=(y*(x*x))*z"),
        ):
            c = next(c for c in library if c.family == "derived_structure" and c.topic == f"{template}:square")
            self.assertEqual(c.expanded, parse_identity(statement))


class CertificationTests(unittest.TestCase):
    def test_definitive_solver_evidence_roundtrips_without_a_rewrite_proof(self):
        theory = Theory("comm", (parse_identity("x*y=y*x"),))
        candidate = Candidate("basic", "test", "test", parse_identity("(x*y)*(z*w)=(y*x)*(w*z)"))
        for backend in ("cvc5", "vampire"):
            with self.subTest(backend=backend):
                evidence = attestation(theory.axioms, candidate.expanded, backend)
                with patch("equational.certification.certifier.find_witness", return_value=(None, "limit", 0, 0)), \
                        patch("equational.certification.certifier.check_entailment", return_value=evidence):
                    result = Certifier(FAST).check(theory.axioms, candidate.expanded)
                self.assertEqual(result, evidence)
                exam = Exam(theory, (Question(candidate, result),))
                with TemporaryDirectory() as directory:
                    path = write_exam_bank(Path(directory)/"bank", (exam,))
                    self.assertEqual(read_exam_bank(path)[0], (exam,))
                with self.assertRaises(ValueError):
                    replace(evidence, prover_output="unknown")
                with self.assertRaises(ValueError):
                    replace(evidence, conclusion=parse_identity("x=y"))

    def test_actual_cvc5_positive_does_not_need_rewrite_recovery(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        conclusion = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        with patch("equational.certification.certifier.find_witness", return_value=(None, "limit", 0, 0)), \
                patch("equational.certification.solvers.run_vampire_proof", return_value="TIMEOUT"):
            result = Certifier(FAST).check(premises, conclusion)
        self.assertEqual(result.status, "proved")
        self.assertEqual(result.backend, "cvc5")
        self.assertIsNone(result.proof)

    def test_vampire_receives_settings_and_proves_before_other_solvers(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        conclusion = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        checker = Certifier(replace(FAST, vampire_timeout_seconds=7, vampire_mode="vampire"))
        with patch("equational.certification.certifier.find_witness", return_value=(None, "limit", 0, 0)), \
                patch("equational.certification.solvers.find_countermodel", side_effect=AssertionError("already proved")), \
                patch("equational.certification.solvers._cvc5_proves_target_portfolio", side_effect=AssertionError("already proved")), \
                patch("equational.certification.solvers.run_vampire_proof", return_value="% SZS status Theorem\n") as vampire:
            result = checker.check(premises, conclusion)
        self.assertEqual(result.backend, "vampire")
        vampire.assert_called_once_with(result.prover_input, 7, mode="vampire")

    def test_countermodel_only_unknown_does_not_block_later_proving(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        conclusion = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        checker = Certifier(FAST)
        with patch("equational.certification.certifier.find_witness", side_effect=AssertionError("model search only")), \
                patch("equational.certification.solvers.find_countermodel", return_value=None), \
                patch("equational.certification.solvers._cvc5_proves_target_portfolio", side_effect=AssertionError("model search only")), \
                patch("equational.certification.solvers.run_vampire_proof", side_effect=AssertionError("model search only")):
            result = checker.check(premises, conclusion, countermodel_only=True)
        self.assertEqual(result.status, "unresolved")
        with patch("equational.certification.certifier.find_witness", return_value=(None, "limit", 0, 0)), \
                patch("equational.certification.solvers.run_vampire_proof", return_value="% SZS status Theorem\n") as vampire:
            result = checker.check(premises, conclusion)
        self.assertEqual(result.status, "proved")
        vampire.assert_called_once()

    def test_changing_vampire_mode_retries_unknown_query(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        conclusion = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        checker = Certifier(FAST)
        with patch("equational.certification.certifier.find_witness", return_value=(None, "limit", 0, 0)), \
                patch("equational.certification.solvers.find_countermodel", return_value=None), \
                patch("equational.certification.solvers._cvc5_proves_target_portfolio", return_value=False), \
                patch("equational.certification.solvers.run_vampire_proof", return_value="TIMEOUT") as vampire:
            self.assertEqual(checker.check(premises, conclusion).status, "unresolved")
            self.assertEqual(checker.check(premises, conclusion).status, "unresolved")
            vampire.assert_called_once()
            checker.solver_settings = replace(checker.solver_settings, vampire_mode="vampire")
            self.assertEqual(checker.check(premises, conclusion).status, "unresolved")
            self.assertEqual(vampire.call_count, 2)

    def test_no_small_countermodel_is_not_a_positive_verdict(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        conclusion = parse_identity("x=y")
        with patch("equational.certification.solvers.find_countermodel", return_value=None), \
                patch("equational.certification.solvers._cvc5_proves_target_portfolio", return_value=False), \
                patch("equational.certification.solvers.run_vampire_proof",
                      return_value="% SZS status CounterSatisfiable\n") as vampire:
            result = Certifier(FAST).check(premises, conclusion)
        self.assertEqual(result.status, "unresolved")
        vampire.assert_called_once()
        with self.assertRaises(ValueError):
            Question(Candidate("basic", "test", "test", conclusion), result)

    def test_certified_lemma_reuse_keeps_support_and_roundtrips(self):
        theory = Theory("comm", (parse_identity("x*y=y*x"),))
        lemma = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        certified = attestation(theory.axioms, lemma)
        checker = Certifier(replace(FAST, lemma_limit=2, proof_steps=1))
        checker.context.remember(certified)
        candidate = Candidate("basic", "test", "test", parse_identity(
            "x*((x*y)*(z*w))=x*((y*x)*(w*z))"))
        unknown = EntailmentCheck(theory.axioms, candidate.expanded, "unresolved", "bounded", detail="budget exhausted")
        # The base one-step rewrite search cannot establish this two-swap claim;
        # simulate a solver timeout to exercise the learned-lemma fallback.
        with patch("equational.certification.certifier.check_entailment", return_value=unknown):
            result = checker.check(theory.axioms, candidate.expanded)
        self.assertEqual(result.status, "proved")
        self.assertEqual(result.backend, "entailed_basis")
        self.assertIn(certified, result.support)
        self.assertEqual(len(result.support[0].proof.steps), 1)
        with TemporaryDirectory() as directory:
            exam = Exam(theory, (Question(candidate, result),))
            self.assertEqual(read_exam_bank(write_exam_bank(Path(directory)/"bank", (exam,)))[0], (exam,))

    def test_conditional_lemmas_never_leak_to_weaker_scopes(self):
        original = axioms((parse_identity("x*x=x"),))
        conditional = original + axioms((parse_identity("x*y=y*x"),), "H")
        lemma = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        checker = Certifier(replace(FAST, lemma_limit=2))
        checker.context.remember(attestation(conditional, lemma))
        with patch.object(checker, "_search_basis", wraps=checker._search_basis) as search:
            result = checker.check(original, parse_identity("x*y=y*x"))
        self.assertEqual(result.status, "refuted")
        self.assertEqual(search.call_args.args[0], original)

    def test_augmented_unknown_remains_unknown_with_original_scope(self):
        premises = axioms((parse_identity("x*y=y*x"),))
        lemma = parse_identity("(x*y)*(z*w)=(y*x)*(w*z)")
        checker = Certifier(replace(FAST, lemma_limit=1))
        checker.context.remember(attestation(premises, lemma))
        conclusion = parse_identity("(x*y)*z=x*(y*z)")

        def unknown(augmented, claim, *args, **kwargs):
            problem = axioms_to_tptp_problem(tuple(a.formula for a in augmented), formula_to_tptp(claim))
            return EntailmentCheck(augmented, claim, "unresolved", "cvc5", detail="timeout",
                                   prover_input=problem, prover_output="unknown")

        with patch.object(checker, "_search_basis", side_effect=unknown):
            result = checker.check(premises, conclusion)
        self.assertEqual(result.status, "unresolved")
        self.assertEqual(result.premises, premises)

    def test_offline_budget_is_separate_and_lemma_limit_is_validated(self):
        online = CertificationSettings()
        self.assertGreater(OFFLINE_CERTIFICATION.solver_timeout_ms, online.solver_timeout_ms)
        self.assertGreater(OFFLINE_CERTIFICATION.proof_steps, online.proof_steps)
        self.assertGreater(OFFLINE_CERTIFICATION.lemma_limit, online.lemma_limit)
        for invalid in (-1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                CertificationSettings(lemma_limit=invalid)
        for overrides in ({"vampire_timeout_seconds": 0}, {"vampire_timeout_seconds": True},
                          {"vampire_timeout_seconds": 1.5}, {"vampire_mode": "invalid"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                CertificationSettings(**overrides)


if __name__ == "__main__":
    unittest.main()
