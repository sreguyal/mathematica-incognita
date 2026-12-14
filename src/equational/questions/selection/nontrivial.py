"""Keep only certified, nontrivial candidates in the selectable pool."""

from __future__ import annotations

from dataclasses import replace

from equational.certification.certifier import validate_query
from equational.persistence import digest
from equational.questions.characterization.quality import axiom_instance, elementary_countermodel
from equational.questions.question_objects import Question
from equational.questions.writing_utils.structural_library import X, Y
from equational.semantics.solver_outcomes import SolverUnknown
from equational.syntax.axioms import axioms


def certify_nontrivial_candidate(theory, candidate, checker, branches, evidence=None, *,
                                min_countermodel_size=3):
    premises = candidate.premises(theory)
    validate_query(premises, candidate.expanded)
    if candidate.premise_scope not in branches:
        branches[candidate.premise_scope] = checker.check(premises, ("eq", X, Y), countermodel_only=True)
    if branches[candidate.premise_scope].status != "refuted":
        return None, "nontrivial_branch_not_certified"
    if candidate.expanded[1] == candidate.expanded[2] or axiom_instance(premises, candidate.expanded):
        return None, "axiom_instance_or_reflexivity"
    try:
        small = elementary_countermodel(
            premises, candidate.expanded, min_countermodel_size=min_countermodel_size,
            solver_timeout_ms=checker.settings.solver_timeout_ms)
    except SolverUnknown:
        return None, "countermodel_threshold_unresolved"
    if small is not None:
        return None, "elementary_countermodel"
    check = evidence or checker.check(premises, candidate.expanded)
    if check.status == "unresolved":
        return None, "unresolved"
    if candidate.assumptions and check.status == "proved":
        base = checker.check(theory.axioms, candidate.expanded, countermodel_only=True)
        if base.status != "refuted":
            return None, "base_alone_or_relevance_unresolved"
        relevance = checker.check(axioms(candidate.assumptions, "H"), candidate.expanded, countermodel_only=True)
        if relevance.status != "refuted":
            return None, "assumptions_alone_or_relevance_unresolved"
    return Question(candidate, check), "eligible"


def merge_candidate(pool, question, source, *, lemma_id=None, detail=None):
    """Deduplicate expanded identities while preserving provenance and origins."""
    key = question.candidate.key
    previous = pool.get(key)
    # Prefer the fixed structural interpretation when another source finds the
    # same formula; neither generation order nor its truth chooses the subject.
    base = previous or question
    if question.candidate.family != "equational" and base.candidate.family == "equational":
        base = question
    other = question if base is previous else previous
    provenance = dict(other.provenance) if other is not None else {}
    # Keep fields such as rule_sequence consistent with the retained evidence,
    # while filling missing fields from the other candidate.
    provenance.update(base.provenance)
    records = [q.provenance for q in (previous, question) if q is not None]
    sources = [s for p in records for s in p.get("generation_sources", ())]
    provenance["generation_sources"] = list({digest(s): s for s in (*sources, source)}.values())
    for field in ("known_lemma_ids", "known_model_ids"):
        provenance[field] = sorted({value for p in records for value in p.get(field, ())})
    if lemma_id and question.track == "deduction":
        provenance["known_lemma_ids"] = sorted(set((*provenance["known_lemma_ids"], lemma_id)))
    witnesses = [w for p in records for w in p.get("transfer_witnesses", ())]
    if detail:
        witnesses.append(detail)
    if witnesses:
        provenance["transfer_witnesses"] = list({digest(w): w for w in witnesses}.values())
    pool[key] = replace(base, provenance=provenance)
