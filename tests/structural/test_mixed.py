from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from equational.questions.exam_serialization import read_exam_bank
from equational.questions.exam_serialization import write_exam_bank
from equational.persistence import write_json
from equational.certification.artifacts import entailment_from_record
from equational.certification.certifier import CertificationSettings
from equational.certification.certifier import Certifier
from equational.exploration.guides import Guide
from equational.inference.policy import ModelPolicy
from equational.experiments_utility.config import Protocol
from equational.experiments_utility.structural import run_experiment
from equational.experiments_utility.design import validate_design
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.questions.exam_generation import ExamSettings, REQUIRED_SUBJECTS, build_exam_bank
from equational.questions.writing_utils.lemma_reuse import inline_lemma
from equational.questions.writing_utils.mutations import near_misses
from equational.questions.characterization import annotate_resources
from equational.questions.selection import certify_nontrivial_candidate, merge_candidate, select_exam_questions
from equational.questions.question_types.equational import write_equational_candidates
from equational.questions.question_types import (
    write_basic_candidates,
    write_derived_object_candidates,
    write_interaction_candidates,
)
from equational.questions.writing_utils.structural_library import X, Y, op
from equational.questions.question_objects import Candidate
from equational.questions.exam import Exam
from equational.questions.question_objects import Question
from equational.questions.question_objects import SUBJECTS
from equational.questions.question_objects import TRACKS
from equational.theories.records import Theory
from equational.theories.properties import BINARY_PROPERTIES
from equational.persistence import digest
from equational.syntax.identities import parse_identity
from equational.syntax.axioms import axioms
from tests.structural.test_structural import FakeClient
from tests.structural.test_structural import fixture
from equational.certification.evidence import EntailmentCheck
from equational.semantics.tables import model_from_table


FAST = CertificationSettings(max_carrier_size=4, solver_timeout_ms=100,
    proof_steps=24, proof_seconds=.05, lemma_limit=16)


@lru_cache(None)
def mixed_fixture():
    theory = Theory("mixed-test", (parse_identity("((x*x)*y)=y*(y*x)"),
                                   parse_identity("((x*y)*z)=x*(z*y)")))
    settings = ExamSettings(per_subject=4, proof_parents=4, rewrite_states=5000,
                             mutations_per_parent=2)
    return build_exam_bank((theory,), settings=settings, certification=FAST)


class MixedTests(unittest.TestCase):
    def test_reusable_lemma_helpers_inline_contexts_and_generate_near_misses(self):
        premises = axioms((parse_identity("x*x=x"),))
        lemma_formula = parse_identity("(x*x)*(x*x)=x")
        middle = op(X, X)
        lemma_proof = EquationalDerivation((lemma_formula[1], middle, X), (
            RewriteStep("A1", (("x", middle),)), RewriteStep("A1", (("x", X),))))
        lemma = EntailmentCheck(premises, lemma_formula, "proved", "rewrite_replay", proof=lemma_proof)
        term = op(Y, op(X, Y))
        small, big = op(X, term), op(X, op(op(term, term), op(term, term)))
        short = EquationalDerivation((big, small), (RewriteStep("L1", (("x", term),), (1,)),))
        self.assertEqual(inline_lemma(short, lemma).rule_ids, ("A1", "A1"))

        formula = parse_identity("(x*y)*x=x*(y*x)")
        variants = list(near_misses(formula))
        self.assertGreater(len(variants), 1)
        self.assertIn(parse_identity("(y*y)*x=x*(y*x)"), variants)

    def test_subject_is_independent_of_answer_and_tracks_stay_private(self):
        unconditional = (
            *write_basic_candidates(),
            *write_derived_object_candidates(),
            *write_interaction_candidates(),
        )
        candidates = unconditional
        self.assertEqual({candidate.family for candidate in candidates},
                         set(SUBJECTS)-{"assumptions", "axiom_ablation", "equational"})
        for q in fixture().questions:
            self.assertEqual(q.track, "deduction" if q.answer == "follows" else "refutation")
            self.assertNotIn(q.track, q.candidate.text)
        with self.assertRaises(ValueError):
            Candidate("basic", "bad", "bad", parse_identity("x*x=x"), assumptions=(parse_identity("x*y=y*x"),))

    def test_basic_candidates_are_only_named_structural_laws(self):
        candidates = write_basic_candidates()
        self.assertEqual({c.template for c in candidates}, set(BINARY_PROPERTIES))
        self.assertEqual(len(candidates), len(BINARY_PROPERTIES))
        self.assertTrue(all(c.family == "basic" for c in candidates))

    def test_short_equations_enter_equational_pool_with_checked_answers(self):
        theory = Theory("short-equations", (parse_identity("(x*x)*y=y*(y*x)"),
                                            parse_identity("(x*y)*z=x*(z*y)")))
        formulas = (parse_identity("(x*y)*x=y*(x*y)"), parse_identity("(x*y)*x=x*(y*y)"))
        checker, branches, pool = Certifier(FAST), {}, {}
        settings = ExamSettings(short_candidates=2, seed=17)

        def offer(candidate, source, evidence=None, **kwargs):
            question, status = certify_nontrivial_candidate(
                theory, candidate, checker, branches, evidence,
                min_countermodel_size=settings.min_countermodel_size)
            self.assertEqual(status, "eligible")
            merge_candidate(pool, question, source, **kwargs)

        module = "equational.questions.question_types.equational."
        with patch(module+"short_identities", return_value=formulas) as sample, \
             patch(module+"generate_lemma_items", return_value=([], {})):
            write_equational_candidates(
                theory, (theory,), {theory.id: []},
                {theory.id: {"regular_rewriting_supported": True}},
                checker, settings, offer, None)
        sample.assert_called_once_with(2, 17)
        self.assertEqual({q.candidate.claim: q.answer for q in pool.values()},
                         {formulas[0]: "follows", formulas[1]: "does_not_follow"})
        for q in pool.values():
            self.assertEqual(q.candidate.family, "equational")
            self.assertEqual(q.provenance["generation_sources"], [{"kind": "short_identity"}])
            self.assertEqual(q.evidence.premises, theory.axioms)

    def test_axiom_ablation_candidates_use_only_retained_base_axioms(self):
        theory = Theory("ablation", (parse_identity("x*x=x"), parse_identity("x*y=y*x")))
        candidate = Candidate("axiom_ablation", "omit_A1:test", "test",
                              parse_identity("x*y=y*x"), omitted_axioms=(1,))
        self.assertEqual([a.id for a in candidate.premises(theory)], ["A2"])
        self.assertIn("do not assume A1", candidate.text)
        with self.assertRaisesRegex(ValueError, "not present"):
            replace(candidate, omitted_axioms=(3,)).premises(theory)

    def test_cross_theory_consequences_are_recertified_and_shortfalls_exclude(self):
        source = Theory("source", (parse_identity("x*x=x"),))
        destination = Theory("destination", (parse_identity("x*y=y*x"),))
        formula = parse_identity("(x*x)*(y*y)=x*y")
        evidence = Certifier(FAST).check(source.axioms, formula)
        self.assertEqual(evidence.status, "proved")
        parents = {source.id: [evidence], destination.id: []}
        mining = {t.id: {"regular_rewriting_supported": True, "states": 0}
                  for t in (source, destination)}
        captured = []
        def capture(pool, settings):
            captured.append(pool)
            return ()
        module = "equational.questions.exam_generation."
        equational = "equational.questions.question_types.equational."
        with patch(module+"write_basic_candidates", return_value=()), \
             patch(module+"write_derived_object_candidates", return_value=()), \
             patch(module+"write_interaction_candidates", return_value=()), \
             patch(module+"write_basic_assumption_questions", return_value=((), {})), \
             patch(module+"write_assumption_questions", return_value=((), {})), \
             patch(module+"prepare_equational_sources", return_value=(parents, mining)), \
             patch(equational+"short_identities", return_value=()), \
             patch(equational+"generate_lemma_items", return_value=([], {})), \
             patch(module+"select_exam_questions", side_effect=capture):
            # This refutation has a size-two witness; permit it to isolate
            # cross-theory recertification from the difficulty screen.
            exams, diagnostics = build_exam_bank(
                (source, destination), certification=FAST,
                settings=ExamSettings(min_countermodel_size=2))
        self.assertFalse(exams)
        original = next(q for q in captured[0] if q.candidate.claim == formula)
        borrowed = next(q for q in captured[1] if q.candidate.claim == formula)
        self.assertEqual(original.track, "deduction")
        self.assertEqual(borrowed.track, "refutation")
        self.assertIn("neighbor_target", {s["kind"] for s in borrowed.provenance["generation_sources"]})
        self.assertTrue(all(set(d["shortfalls"]) == set(SUBJECTS) for d in diagnostics))

    def test_dedup_keeps_multiple_origins_without_changing_subject(self):
        original = fixture().questions[0]
        basic = replace(original, candidate=replace(original.candidate, family="basic"), provenance={
            "generation_sources": [{"kind": "structural_template"}],
            "known_lemma_ids": ["Lbasic"], "known_model_ids": ["Mbasic"],
            "transfer_witnesses": [{"origin": "basic"}]})
        equation = replace(original, candidate=replace(original.candidate, family="equational"), provenance={
            "generation_sources": [{"kind": "generated_consequence"}],
            "known_lemma_ids": ["Lequation"], "known_model_ids": ["Mequation"],
            "transfer_witnesses": [{"origin": "equation"}]})
        pool = {}
        merge_candidate(pool, equation, {"kind": "generated_consequence"}, lemma_id="Lextra", detail={"origin": "extra"})
        merge_candidate(pool, basic, {"kind": "structural_template"})
        merge_candidate(pool, equation, {"kind": "generated_consequence"})
        self.assertEqual(len(pool), 1)
        q, = pool.values()
        self.assertEqual(q.candidate.family, "basic")
        self.assertEqual(len(q.provenance["generation_sources"]), 2)
        self.assertEqual(q.provenance["known_lemma_ids"], ["Lbasic", "Lequation", "Lextra"])
        self.assertEqual(q.provenance["known_model_ids"], ["Mbasic", "Mequation"])
        self.assertEqual(q.provenance["transfer_witnesses"],
                         [{"origin": "equation"}, {"origin": "extra"}, {"origin": "basic"}])
        self.assertEqual(equation.provenance["transfer_witnesses"], [{"origin": "equation"}])
        self.assertEqual(basic.provenance["transfer_witnesses"], [{"origin": "basic"}])

    def test_models_are_deduplicated_up_to_relabeling(self):
        theory = Theory("t", (parse_identity("((x*y)*z)=x*(z*y)"),))
        table = ((2,0,2), (2,1,2), (2,2,2))
        permutation = (1,2,0)
        renamed = [[0]*3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                renamed[permutation[i]][permutation[j]] = permutation[table[i][j]]
        claim = parse_identity("x*y=y*x")
        pool = []
        for t in (table, tuple(map(tuple, renamed))):
            evidence = EntailmentCheck(theory.axioms, claim, "refuted", "test", countermodel=t)
            pool.append(Question(Candidate("basic", "commutativity", "commutativity", claim), evidence,
                                 {"known_lemma_ids": [], "generation_sources": []}))
        annotated, resources = annotate_resources(theory, pool, {})
        self.assertEqual(len(resources["models"]), 1)
        self.assertEqual(annotated[0].provenance["known_model_ids"], annotated[1].provenance["known_model_ids"])

    def test_mixed_generation_balances_exam_with_basic_equational_offset(self):
        exams, diagnostics = mixed_fixture()
        self.assertEqual(len(exams), 1, diagnostics[0]["counts"])
        exam, = exams
        self.assertTrue(set(REQUIRED_SUBJECTS) <= set(exam.families))
        self.assertEqual(len(exam.questions), len({q.candidate.key for q in exam.questions}))
        self.assertEqual(diagnostics[0]["valuation_counts"], dict(Counter(q.answer for q in exam.questions)))
        self.assertEqual(sum(q.answer == "follows" for q in exam.questions)*2, len(exam.questions))
        for s in exam.families:
            items = [q for q in exam.questions if q.candidate.family == s]
            self.assertGreaterEqual(len(items), 1 if s == "basic" else 2)
            self.assertLessEqual(len(items), 4)
            difference = sum(1 if q.answer == "follows" else -1 for q in items)
            if s in ("basic", "equational"):
                self.assertLessEqual(abs(difference), 2)
            else:
                self.assertEqual(difference, 0)
        self.assertEqual({q.candidate.template for q in exam.questions if q.candidate.family == "basic"},
                         {"commutativity", "associativity"})
        for q in (q for q in exam.questions if q.candidate.family == "axiom_ablation"):
            profile = q.provenance["ablation_profile"]
            omitted, = q.candidate.omitted_axioms
            self.assertEqual(profile["answers_by_omitted_axiom"][f"A{omitted}"], q.answer)
        self.assertTrue(any(
            {q.answer for q in exam.questions if q.candidate.family == "axiom_ablation"
             and q.candidate.omitted_axioms == (omitted,)} == {"follows", "does_not_follow"}
            for omitted in (1, 2)))
        for q in exam.questions:
            if q.candidate.family == "basic":
                self.assertIn(q.candidate.template, BINARY_PROPERTIES)
            self.assertEqual(q.evidence.premises, q.candidate.premises(exam.theory))
            self.assertTrue(q.provenance["generation_sources"])
            difficulty = q.provenance["difficulty"]
            if q.answer == "follows":
                self.assertGreaterEqual(difficulty["rewrite_steps_lower_bound"], 3)
            else:
                self.assertGreaterEqual(difficulty["countermodel_size_lower_bound"], 3)
            if q.candidate.family == "axiom_ablation":
                omitted, = q.candidate.omitted_axioms
                self.assertNotIn(f"A{omitted}", {a.id for a in q.evidence.premises})
                self.assertIn(f"do not assume A{omitted}", q.candidate.text)
                self.assertEqual(Certifier(FAST).check(
                    exam.theory.axioms, q.candidate.expanded).status, "proved")
            if q.track == "refutation":
                self.assertTrue(q.provenance["known_model_ids"])
                m = model_from_table(q.evidence.countermodel)
                self.assertTrue(all(m.satisfies(a.formula) for a in q.evidence.premises))
                self.assertFalse(m.satisfies(q.candidate.expanded))
        self.assertNotIn("proof_interval", {r["source"]["kind"]
                                            for r in diagnostics[0]["candidate_checks"]})
        self.assertTrue(all("interval_seed_index" not in r["source"]
                            for r in diagnostics[0]["candidate_checks"]))
        self.assertEqual(sum(r["source"]["kind"] == "short_identity"
                             for r in diagnostics[0]["candidate_checks"]), ExamSettings().short_candidates)
        # Every named property is considered, including those with candidates
        # of only one answer; balancing happens in the final subject selection.
        self.assertEqual(len(diagnostics[0]["basic_assumption_generation"]["hypotheses"]), 8)
        self.assertTrue(all(not q.candidate.definitions for q in exam.questions
                            if q.candidate.family == "assumptions"))

    def test_bank_retains_basic_questions_independently_for_each_theory(self):
        first, second = fixture(), fixture(True)
        selections = (first.questions, tuple(q for q in second.questions
                                             if q.candidate.family != "basic"))
        module = "equational.questions.exam_generation."
        with patch(module+"REQUIRED_SUBJECTS", ("derived_structure", "assumptions")), \
             patch(module+"prepare_equational_sources", return_value=(
                 {}, {e.theory.id: {} for e in (first, second)})), \
             patch(module+"write_basic_candidates", return_value=()), \
             patch(module+"write_derived_object_candidates", return_value=()), \
             patch(module+"write_interaction_candidates", return_value=()), \
             patch(module+"write_basic_assumption_questions", return_value=((), {})), \
             patch(module+"write_assumption_questions", return_value=((), {})), \
             patch(module+"write_equational_candidates", return_value={"lemmas": {}, "proof_parents": []}), \
             patch(module+"write_axiom_ablation_candidates", return_value=((), {})), \
             patch(module+"select_exam_questions", side_effect=selections):
            exams, diagnostics = build_exam_bank((first.theory, second.theory), certification=FAST)
        self.assertEqual(len(exams), 2)
        for exam, selected, diagnostic in zip(exams, selections, diagnostics):
            self.assertEqual(exam.questions, selected)
            self.assertEqual(set(exam.families), {q.candidate.family for q in selected})
            self.assertEqual(diagnostic["counts"], dict(Counter(q.candidate.family for q in selected)))
        self.assertIn("basic", exams[0].families)
        self.assertNotIn("basic", exams[1].families)
        with TemporaryDirectory() as directory:
            path = write_exam_bank(Path(directory)/"bank", exams, diagnostics=diagnostics)
            self.assertEqual(read_exam_bank(path)[0], exams)

    def test_assumption_valuation_pair_may_use_different_properties(self):
        formula = parse_identity("x=x")
        provenance = {"known_lemma_ids": [], "known_model_ids": [],
                      "generation_sources": [{"kind": "test"}]}
        follows = SimpleNamespace(answer="follows",
            provenance={**provenance, "difficulty": {"rewrite_steps_lower_bound": 3}},
            candidate=SimpleNamespace(family="assumptions", topic="associativity:a",
                template="a", assumptions=(parse_identity("(x*y)*z=x*(y*z)"),), expanded=formula))
        does_not_follow = SimpleNamespace(answer="does_not_follow",
            provenance={**provenance, "difficulty": {"countermodel_size_lower_bound": 3}},
            candidate=SimpleNamespace(family="assumptions", topic="commutativity:b",
                template="b", assumptions=(parse_identity("x*y=y*x"),), expanded=formula))
        settings = ExamSettings(per_subject=2, max_per_topic=2)
        selected = select_exam_questions((follows, does_not_follow), settings)
        self.assertEqual({id(q) for q in selected}, {id(follows), id(does_not_follow)})

    def test_assumption_valuation_cap_is_configurable_and_preserves_balance(self):
        commutative = parse_identity("x*y=y*x")
        associative = parse_identity("(x*y)*z=x*(y*z)")
        for cells in (
            ((commutative, "follows"), (associative, "does_not_follow")),
            ((commutative, "follows"), (commutative, "does_not_follow")),
            ((commutative, "follows"), (commutative, "does_not_follow"),
             (associative, "follows"), (associative, "does_not_follow")),
        ):
            pool = []
            for assumption, answer in cells:
                term = X if answer == "follows" else Y
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                for index in range(4):
                    term = op(term, Y)
                    # Different topic labels must not bypass the assumption cap.
                    candidate = Candidate("assumptions", f"source-{index}", "test",
                                          ("eq", term, Y), assumptions=(assumption,))
                    pool.append(SimpleNamespace(candidate=candidate, answer=answer,
                        provenance={"difficulty": difficulty, "known_lemma_ids": [],
                                    "known_model_ids": [], "generation_sources": [{"kind": "test"}]}))
            for settings in (ExamSettings(), *(ExamSettings(max_per_assumption_valuation=cap)
                                               for cap in (1, 3, 4))):
                cap = settings.max_per_assumption_valuation
                with self.subTest(cells=cells, cap=cap):
                    selected = select_exam_questions(pool, settings)
                    count = min(settings.per_subject, len(cells)*cap)
                    self.assertEqual(len(selected), count)
                    self.assertEqual(Counter(q.answer for q in selected),
                                     {"follows": count//2, "does_not_follow": count//2})
                    counts = Counter((q.candidate.assumptions, q.answer) for q in selected)
                    self.assertTrue(all(value <= cap for value in counts.values()))
        self.assertEqual(ExamSettings().max_per_assumption_valuation, 2)

    def test_derived_structure_pools_quota_and_balance_across_tags(self):
        candidates = (*write_derived_object_candidates(), *write_interaction_candidates())
        pool = []
        for tag, answer in (("operation_laws", "follows"),
                            ("preservation", "does_not_follow")):
            for candidate in [c for c in candidates if c.category_tag == tag][:4]:
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                pool.append(SimpleNamespace(candidate=candidate, answer=answer,
                    provenance={"difficulty": difficulty, "known_lemma_ids": [],
                                "known_model_ids": [], "generation_sources": [{"kind": "test"}]}))
        for count in (2, 4, 8):
            with self.subTest(per_subject=count):
                selected = select_exam_questions(pool, ExamSettings(per_subject=count))
                self.assertEqual(len(selected), count)
                self.assertEqual(Counter(q.answer for q in selected),
                                 {"follows": count//2, "does_not_follow": count//2})
                self.assertEqual({q.candidate.category_tag for q in selected},
                                 {"operation_laws", "preservation"})
        # Neither tag can fill a balanced subject independently; together they can.
        self.assertEqual(select_exam_questions(pool[:4], ExamSettings()), ())
        self.assertEqual(select_exam_questions(pool[4:], ExamSettings()), ())

    def test_derived_structure_can_use_one_tag_or_spread_across_available_tags(self):
        candidates = (*write_derived_object_candidates(), *write_interaction_candidates())
        pool = []
        for tag in ("operation_laws", "preservation", "image_laws"):
            tagged = [c for c in candidates if c.category_tag == tag][:4]
            for index, candidate in enumerate(tagged):
                answer = "follows" if index % 2 else "does_not_follow"
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                pool.append(SimpleNamespace(candidate=candidate, answer=answer,
                    provenance={"difficulty": difficulty, "known_lemma_ids": [],
                                "known_model_ids": [], "generation_sources": [{"kind": "test"}]}))
        selected = select_exam_questions(pool[:4], ExamSettings(per_subject=4))
        self.assertEqual(len(selected), 4)
        self.assertEqual({q.candidate.category_tag for q in selected}, {"operation_laws"})
        selected = select_exam_questions(pool, ExamSettings(per_subject=8))
        self.assertEqual(len(selected), 8)
        self.assertEqual({q.candidate.category_tag for q in selected},
                         {"operation_laws", "preservation", "image_laws"})

    def test_ablation_selection_fills_each_omission_answer_cell(self):
        formula = parse_identity("x*y=y*x")
        questions = []
        profiles = {
            "survives": ("survives_each_ablation", ("follows", "follows")),
            "combination": ("requires_combination", ("does_not_follow", "does_not_follow")),
            "needs_a1": ("requires_A1", ("does_not_follow", "follows")),
            "needs_a2": ("requires_A2", ("follows", "does_not_follow")),
        }
        for profile_id, (kind, answers) in profiles.items():
            profile = {"id": profile_id, "kind": kind,
                       "answers_by_omitted_axiom": {
                           f"A{i}": answer for i, answer in enumerate(answers, 1)}}
            for omitted, answer in enumerate(answers, 1):
                candidate = SimpleNamespace(family="axiom_ablation",
                    topic=f"omit_A{omitted}:{profile_id}", template="test",
                    omitted_axioms=(omitted,), expanded=formula)
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                questions.append(SimpleNamespace(answer=answer, candidate=candidate,
                    provenance={"ablation_profile": profile, "difficulty": difficulty}))
        selected = select_exam_questions(questions,
            SimpleNamespace(seed=0, per_subject=8, max_per_topic=4,
                            min_rewrite_steps=3, min_countermodel_size=3))
        self.assertEqual(len(selected), 8)
        self.assertEqual(Counter((q.candidate.omitted_axioms[0], q.answer)
                                 for q in selected), {
            (1, "follows"): 2, (1, "does_not_follow"): 2,
            (2, "follows"): 2, (2, "does_not_follow"): 2})

    def test_ablation_selection_rejects_global_only_balance(self):
        formula = parse_identity("x*y=y*x")
        questions = []
        for profile_id in ("first", "second"):
            answers = {"A1": "does_not_follow", "A2": "follows"}
            profile = {"id": profile_id, "kind": "requires_A1",
                       "answers_by_omitted_axiom": answers}
            for omitted, answer in enumerate(answers.values(), 1):
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                questions.append(SimpleNamespace(answer=answer,
                    candidate=SimpleNamespace(family="axiom_ablation",
                        topic=f"omit_A{omitted}:{profile_id}", template="test",
                        omitted_axioms=(omitted,), expanded=formula),
                    provenance={"ablation_profile": profile, "difficulty": difficulty}))
        selected = select_exam_questions(questions,
            SimpleNamespace(seed=0, per_subject=4, max_per_topic=4,
                            min_rewrite_steps=3, min_countermodel_size=3))
        self.assertEqual(selected, ())

    def test_ablation_selection_requires_only_one_mixed_omission(self):
        formula = parse_identity("x*y=y*x")
        questions = []
        for omitted, answer, count in ((1, "follows", 4), (1, "does_not_follow", 1),
                                       (2, "does_not_follow", 4)):
            for index in range(count):
                difficulty = ({"rewrite_steps_lower_bound": 3} if answer == "follows"
                              else {"countermodel_size_lower_bound": 3})
                questions.append(SimpleNamespace(answer=answer,
                    candidate=SimpleNamespace(family="axiom_ablation",
                        topic=f"omit_A{omitted}:{answer}:{index}", template="test",
                        omitted_axioms=(omitted,), expanded=formula),
                    provenance={"difficulty": difficulty}))
        for limit in (2, 4, 6, 8):
            with self.subTest(per_subject=limit):
                selected = select_exam_questions(questions,
                    SimpleNamespace(seed=0, per_subject=limit, max_per_topic=4,
                                    min_rewrite_steps=3, min_countermodel_size=3))
                self.assertEqual(len(selected), limit)
                self.assertEqual(Counter(q.answer for q in selected),
                                 {"follows": limit//2, "does_not_follow": limit//2})
                self.assertEqual({q.answer for q in selected if q.candidate.omitted_axioms == (1,)},
                                 {"follows", "does_not_follow"})
                if limit > 2:
                    self.assertTrue(any(q.candidate.omitted_axioms == (2,) for q in selected))

        # The qualifying pair must survive both the difficulty and topic caps.
        negative = next(q for q in questions if q.answer == "does_not_follow"
                        and q.candidate.omitted_axioms == (1,))
        negative.provenance["difficulty"]["countermodel_size_lower_bound"] = 2
        settings = SimpleNamespace(seed=0, per_subject=8, max_per_topic=4,
                                   min_rewrite_steps=3, min_countermodel_size=3)
        self.assertEqual(select_exam_questions(questions, settings), ())
        negative.provenance["difficulty"]["countermodel_size_lower_bound"] = 3
        for q in questions:
            q.candidate.topic = "shared"
        settings.max_per_topic = 1
        self.assertEqual(select_exam_questions(questions, settings), ())

    def test_roundtrip_no_public_track_leak(self):
        exams, diagnostics = mixed_fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_exam_bank(root/"bank", exams, settings=ExamSettings(per_subject=4), diagnostics=diagnostics)
            restored, record = read_exam_bank(root/"bank")
            self.assertEqual([q.track for q in restored[0].questions], [q.track for q in exams[0].questions])
            self.assertEqual([q.candidate.category_tag for q in restored[0].questions],
                             [q.candidate.category_tag for q in exams[0].questions])
            for q in restored[0].questions:
                if q.candidate.family != "assumptions":
                    continue
                if q.answer == "follows":
                    for field, premises in (("base_countermodel", restored[0].theory.axioms),
                                            ("hypothesis_only_countermodel", axioms(q.candidate.assumptions, "H"))):
                        witness = entailment_from_record(q.provenance[field])
                        self.assertEqual(witness.status, "refuted")
                        self.assertEqual(witness.premises, premises)
                        self.assertEqual(witness.conclusion, q.candidate.expanded)
                    self.assertEqual(q.provenance["rule_sequence"], list(q.evidence.proof.rule_ids))
                    self.assertIn("shape", q.provenance)
                else:
                    self.assertTrue(q.provenance["positive_question_id"])
            exam_text = (root/"bank"/"public"/"theory-001"/"exam.md").read_text()
            answer_key = (root/"bank"/"answer_key.md").read_text()
            self.assertEqual(exam_text.count("### Question "), len(exams[0].questions))
            self.assertEqual(answer_key.count("### Question "), len(exams[0].questions))
            self.assertIn("- Answer: `", answer_key)
            self.assertEqual(list((root/"bank"/"public").rglob("question-*.md")), [])
            for path in (root/"bank"/"public").rglob("*"):
                if path.is_file():
                    for private in ("deduction", "refutation", "generation_sources", "known_lemma_ids", "track", "generated_consequence",
                                    "category_tag", "operation_laws", "preservation", "image_laws"):
                        self.assertNotIn(private, path.read_text())
            self.assertIn("Category tag", answer_key)
            self.assertIn("| Category tag |", (root/"bank"/"summary.md").read_text())
            self.assertFalse((root/"bank"/"calibration").exists())
            record["exams"][0]["questions"][0]["track"] = "wrong"
            record["bank_id"] = digest({k:v for k,v in record.items() if k != "bank_id"})
            write_json(root/"tampered.json", record)
            with self.assertRaises(ValueError):
                read_exam_bank(root/"tampered.json")

    def test_scoring_separates_tracks_and_resource_clusters(self):
        exams, _ = mixed_fixture()
        exam = exams[0]
        guide = Guide("saved", exam.theory.id, 0, "A theory account.")
        client = FakeClient(exams)
        with TemporaryDirectory() as directory:
            root = Path(directory)/"run"
            report = run_experiment(exams, explorers={}, receivers={"test": ModelPolicy(max_tokens=2000)},
                guides=(guide,), client=client, protocol=Protocol(repetitions=1, guide_pairing="all", plots=False), output=root, bank_id="test")
            text = (root/"report.md").read_text()
            records = json.loads((root/"run.json").read_text())["predictions"]
        self.assertEqual(report["baselines"]["test"][exam.theory.id], .5)
        cell = report["cells"][0]
        self.assertEqual(cell["tracks"]["deduction"]["gain"], 0)
        self.assertEqual(cell["tracks"]["refutation"]["gain"], 1)
        self.assertEqual(cell["assisted_accuracy"], 1)
        self.assertEqual(set(cell["theories"][0]["assisted_profile"]["tracks"]["refutation"]["subjects"]),
                         set(exam.families))
        self.assertTrue(cell["theories"][0]["assisted_profile"]["known_resource_clusters"])
        self.assertIn("Always answering either label scores 50%", text)
        self.assertIn("Answered wrong", text)
        self.assertTrue(all(row["track"] in TRACKS for row in records))
        for _, request, _ in client.calls:
            self.assertNotIn("deduction", request.prompt)
            self.assertNotIn("refutation", request.prompt)

    def test_declared_categories_must_contain_questions(self):
        exam = mixed_fixture()[0][0]
        smaller = replace(exam, questions=tuple(q for q in exam.questions if q.candidate.family != "equational"))
        with self.assertRaisesRegex(ValueError, "no questions"):
            validate_design((smaller,), {}, {"test": ModelPolicy()}, Protocol(), ())


if __name__ == "__main__":
    unittest.main()
