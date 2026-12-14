"""Generate a mixed exam from characterized and selected questions."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from equational.certification.certifier import Certifier, OFFLINE_CERTIFICATION
from equational.questions.characterization import (
    annotate_witness_difficulty,
    annotate_resources,
    resource_coverage,
)
from equational.questions.exam import Exam
from equational.questions.question_objects import DERIVED_STRUCTURE_TAGS, SUBJECTS
from equational.questions.question_types import (
    AssumptionSettings,
    annotate_ablation_profiles,
    write_axiom_ablation_candidates,
    write_basic_assumption_questions,
    write_assumption_questions,
    write_basic_candidates,
    write_derived_object_candidates,
    write_interaction_candidates,
)
from equational.questions.question_types.equational import (
    prepare_equational_sources,
    write_equational_candidates,
)
from equational.questions.selection import (
    certify_nontrivial_candidate,
    merge_candidate,
    select_exam_questions,
)
from equational.questions.writing_utils.proof_origins import proof_id
from equational.questions.writing_utils.structural_library import deduplicate
from equational.theories.records import theory_record


REQUIRED_SUBJECTS = tuple(subject for subject in SUBJECTS if subject != "basic")


@dataclass(frozen=True)
class ExamSettings:
    per_subject: int = 8
    minimum_per_subject: int = 2
    max_per_topic: int = 4
    max_per_assumption_valuation: int = 2
    short_candidates: int = 48
    proof_parents: int = 12
    rewrite_states: int = 12000
    max_rewrite_steps: int = 10
    mutations_per_parent: int = 4
    neighbor_targets: int = 12
    min_rewrite_steps: int = 3
    min_countermodel_size: int = 3
    seed: int = 0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or (name != "seed" and value < 1):
                raise ValueError(f"{name} must be a positive integer (seed may be any integer)")
        if self.min_rewrite_steps > self.max_rewrite_steps:
            raise ValueError("min_rewrite_steps must not exceed max_rewrite_steps")
        if (self.per_subject % 2 or self.minimum_per_subject % 2
                or self.minimum_per_subject > self.per_subject or self.max_rewrite_steps < 2
                or not 2 <= self.min_countermodel_size <= 5):
            raise ValueError("subject counts must be even, minimum <= target, and rewrite limit >= 2")


def build_exam_bank(theories, *, settings=ExamSettings(), certification=OFFLINE_CERTIFICATION,
                    progress=None, on_theory_complete=None):
    parents, mining = prepare_equational_sources(theories, settings)
    exams, diagnostics = [], []
    for theory in theories:
        if progress:
            progress(f"Building mixed bank for {theory.name}: {len(SUBJECTS)} subjects, two private tracks")
        checker, branches, pool, checks = Certifier(certification), {}, {}, []
        def offer(candidate, source, evidence=None, lemma_id=None, detail=None):
            q, status = certify_nontrivial_candidate(
                theory, candidate, checker, branches, evidence,
                min_countermodel_size=settings.min_countermodel_size)
            checks.append({"id": candidate.id_for(theory), "source": source, "status": status})
            if q:
                merge_candidate(pool, q, source, lemma_id=lemma_id, detail=detail)
            return q
        unconditional = (
            *write_basic_candidates(),
            *write_derived_object_candidates(),
            *write_interaction_candidates(),
        )
        structural = deduplicate(unconditional)
        for i, candidate in enumerate(structural):
            if progress and i % 80 == 0:
                progress(f"{theory.name}: certifying structural candidate {i}")
            offer(candidate, {"kind": "structural_template", "template": candidate.template})
        assumption_settings = AssumptionSettings(
            max_hypotheses=max(2, (settings.per_subject + 3)//4),
            rewrite_states=settings.rewrite_states,
            max_rewrite_steps=min(5, settings.max_rewrite_steps), seed=settings.seed)
        basic_assumptions, basic_assumption_diagnostics = write_basic_assumption_questions(
            theory, checker, settings=assumption_settings, progress=progress,
            min_countermodel_size=settings.min_countermodel_size)
        for question in basic_assumptions:
            merge_candidate(pool, question, {"kind": "basic_assumption_rewrite"})
        assumption_questions, assumption_diagnostics = write_assumption_questions(
            theory, checker, settings=assumption_settings, progress=progress,
            min_countermodel_size=settings.min_countermodel_size)
        for question in assumption_questions:
            merge_candidate(pool, question, {"kind": "hypothetical_rewrite"})
        equational = write_equational_candidates(
            theory, theories, parents, mining, checker, settings, offer, progress)
        lemmas = equational["lemmas"]
        own_parents = equational["proof_parents"]
        ablation_sources = tuple(pool.values())
        ablation_candidates, ablation_generation = write_axiom_ablation_candidates(
            theory, ablation_sources, settings=settings)
        for candidate in ablation_candidates:
            omitted, = candidate.omitted_axioms
            origin = candidate.topic.split(":", 1)[-1]
            source = {"kind": "axiom_ablation", "omitted_axiom": f"A{omitted}"}
            if origin.startswith("retained_A"):
                source["candidate_origin"] = origin
            offer(candidate, source)
        pool = {q.candidate.key: q for q in annotate_ablation_profiles(theory, pool.values())}
        pool, resources = annotate_resources(theory, list(pool.values()), lemmas)
        pool = annotate_witness_difficulty(
            pool, min_rewrite_steps=settings.min_rewrite_steps,
            min_countermodel_size=settings.min_countermodel_size,
            solver_timeout_ms=certification.solver_timeout_ms,
            rewrite_states=certification.proof_states,
            rewrite_seconds=certification.proof_seconds)
        selected = select_exam_questions(pool, settings)
        counts = Counter(q.candidate.family for q in selected)
        valuation_counts = Counter(q.answer for q in selected)
        admitted = (all(counts[s] >= settings.minimum_per_subject for s in REQUIRED_SUBJECTS)
                    and valuation_counts["follows"] == valuation_counts["does_not_follow"])
        coverage = resource_coverage(theory, selected, resources)
        diagnostics.append({"theory": theory_record(theory), "families": SUBJECTS, "admitted": admitted,
            "counts": dict(counts), "shortfalls": {s: settings.per_subject-counts[s] for s in SUBJECTS},
            "valuation_counts": dict(valuation_counts),
            "derived_structure_tags": {
                tag: dict(Counter(q.answer for q in selected
                                  if q.candidate.family == "derived_structure"
                                  and q.candidate.category_tag == tag))
                for tag in DERIVED_STRUCTURE_TAGS},
            "candidate_statuses": dict(Counter(c["status"] for c in checks)), "candidate_checks": checks,
            "assumption_generation": assumption_diagnostics,
            "basic_assumption_generation": basic_assumption_diagnostics,
            "ablation_generation": ablation_generation,
            "mining": mining[theory.id], "proof_parents": {proof_id(p): asdict(p) for p in own_parents},
            "known_resource_coverage": coverage,
            "selection_policy": (
                "derived structure, assumptions, axiom ablation, and "
                "equational subjects required; basic is optional, including a single qualifying question; "
                "maximize basic coverage with answer counts differing by at most two, "
                "prioritizing commutativity, associativity, and idempotence; "
                "equational questions offset basic imbalance, with an odd section size when needed; "
                "equal valuations across the whole exam and within all other subjects, "
                "pooled across derived structure tags; "
                "axiom ablation requires both "
                "valuations for at least one omitted axiom")})
        if admitted:
            families = tuple(subject for subject in SUBJECTS if counts[subject])
            exams.append(Exam(theory, selected, families))
        if on_theory_complete:
            on_theory_complete(exams[-1] if admitted else None, diagnostics[-1])
        if progress:
            progress(f"{theory.name}: {'admitted' if admitted else 'excluded'}; {dict(counts)}")
    return tuple(exams), diagnostics
