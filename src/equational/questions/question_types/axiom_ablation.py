"""Write and group questions about consequences under axiom removal."""

from collections import defaultdict
from dataclasses import replace

from equational.persistence import digest
from equational.questions.question_objects import Candidate
from equational.questions.writing_utils.structural_library import deduplicate
from equational.questions.writing_utils.rewrite_mining import TheoremSettings, theorem_questions
from equational.syntax.formulas import collect_vars, identity_equivalence_key


def write_axiom_ablation_candidates(theory, questions, *, settings):
    """Recheck plain equational consequences under every axiom omission."""
    consequences = []
    retained_basis_mining = {}
    for retained_index, axiom in enumerate(theory.axioms, 1):
        regular = collect_vars(axiom.formula[1]) == collect_vars(axiom.formula[2])
        result = theorem_questions((axiom,), settings=TheoremSettings(
            max_questions=settings.proof_parents,
            min_rewrite_steps=settings.min_rewrite_steps,
            max_rewrite_steps=settings.max_rewrite_steps,
            max_seed_term_nodes=7,
            max_term_nodes=13,
            max_states=settings.rewrite_states,
            random_seed=settings.seed + retained_index,
        )) if regular else None
        retained_basis_mining[f"A{retained_index}"] = {
            "regular_rewriting_supported": regular,
            "candidate_count": result.candidate_count if result else 0,
            "questions": len(result.questions) if result else 0,
            "seeds": result.seeds_explored if result else 0,
            "states": result.states_explored if result else 0,
            "state_limit_reached": result.state_limit_reached if result else False,
        }
        if result:
            consequences.extend(
                Candidate("equational", f"retained_A{retained_index}", "identity",
                          evidence.conclusion)
                for evidence in result.questions
            )

    # Keep premise removal as the question's additional demand. Do not turn
    # derived-object or interaction templates into ablations, even by expanding
    # away their definitions.
    consequences.extend(q.candidate for q in questions
                        if q.answer == "follows" and q.candidate.family in ("basic", "equational")
                        and not q.candidate.definitions and not q.candidate.assumptions
                        and not q.candidate.omitted_axioms)
    candidates = deduplicate(
        replace(candidate, family="axiom_ablation",
                topic=f"omit_A{index}:{candidate.topic}", omitted_axioms=(index,))
        for index in range(1, len(theory.axioms) + 1)
        for candidate in consequences
    )
    return candidates, {"retained_basis_mining": retained_basis_mining}


def annotate_ablation_profiles(theory, questions):
    """Record every available ablation result without requiring complete groups."""
    groups = defaultdict(list)
    ordinary = []
    for question in questions:
        if question.candidate.family == "axiom_ablation":
            groups[identity_equivalence_key(question.candidate.expanded)].append(question)
        else:
            ordinary.append(question)

    profiled = []
    for formula, group in groups.items():
        by_omission = {q.candidate.omitted_axioms[0]: q for q in group}
        answers = {f"A{i}": by_omission[i].answer for i in sorted(by_omission)}
        necessary = tuple(label for label, answer in answers.items()
                          if answer == "does_not_follow")
        complete = len(by_omission) == len(theory.axioms)
        if not complete:
            kind = "partial_profile"
        elif not necessary:
            kind = "survives_each_ablation"
        elif len(necessary) == len(theory.axioms):
            kind = "requires_combination"
        elif len(necessary) == 1:
            kind = f"requires_{necessary[0]}"
        else:
            kind = "mixed_dependence"
        profile = {"id": digest((theory.id, formula)), "kind": kind,
                   "answers_by_omitted_axiom": answers,
                   "necessary_axioms": list(necessary), "complete": complete}
        for question in group:
            provenance = dict(question.provenance)
            provenance["ablation_profile"] = profile
            profiled.append(replace(question, provenance=provenance))
    return tuple((*ordinary, *profiled))
