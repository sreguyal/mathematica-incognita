"""Write equational candidates from proofs, mutations, lemmas, and short equations."""

from __future__ import annotations

from dataclasses import asdict
from itertools import islice

from equational.certification.artifacts import entailment_from_record
from equational.questions.question_objects import Candidate
from equational.questions.writing_utils.lemma_reuse import LemmaMiningSettings, generate_lemma_items
from equational.questions.writing_utils.mutations import near_misses
from equational.questions.writing_utils.proof_origins import proof_id
from equational.questions.writing_utils.rewrite_mining import TheoremSettings, theorem_questions
from equational.questions.writing_utils.structural_library import short_identities
from equational.syntax.formulas import collect_vars


def prepare_equational_sources(theories, settings):
    parents, mining = {}, {}
    for theory in theories:
        regular = all(collect_vars(formula[1]) == collect_vars(formula[2])
                      for formula in theory.formulas)
        result = theorem_questions(theory.axioms, settings=TheoremSettings(
            max_questions=settings.proof_parents,
            min_rewrite_steps=2,
            max_rewrite_steps=settings.max_rewrite_steps,
            max_seed_term_nodes=7,
            max_term_nodes=13,
            max_states=settings.rewrite_states,
            random_seed=settings.seed,
        )) if regular else None
        parents[theory.id] = list(result.questions) if result else []
        mining[theory.id] = {
            "regular_rewriting_supported": regular,
            "states": result.states_explored if result else 0,
        }
    return parents, mining


def write_equational_candidates(
    theory, theories, parents, mining, checker, settings, offer, progress,
):
    """Offer all equational sources and return their private resources."""
    own_parents = list(parents[theory.id])
    for parent in own_parents:
        parent_id = proof_id(parent)
        offer(
            Candidate("equational", parent_id, "identity", parent.conclusion),
            {"kind": "generated_consequence", "parent_id": parent_id},
            parent,
        )
        for formula in islice(near_misses(parent.conclusion), settings.mutations_per_parent):
            offer(
                Candidate("equational", parent_id, "identity", formula),
                {"kind": "identity_mutation", "parent_id": parent_id},
            )

    neighbors = sorted(
        (other for other in theories if other.id != theory.id),
        key=lambda other: (-len(set(other.formulas) & set(theory.formulas)), other.id),
    )
    borrowed = [
        (neighbor, parent.conclusion)
        for neighbor in neighbors
        for parent in parents[neighbor.id]
    ]
    for neighbor, formula in borrowed[:settings.neighbor_targets]:
        offer(
            Candidate("equational", neighbor.id, "identity", formula),
            {"kind": "neighbor_target", "source_theory_id": neighbor.id},
        )

    lemmas = {}
    if mining[theory.id]["regular_rewriting_supported"]:
        lemma_items, _ = generate_lemma_items(
            theory,
            checker,
            LemmaMiningSettings(
                item_limit=8,
                seed=settings.seed,
                lemma_states=settings.rewrite_states,
                application_states=settings.rewrite_states,
            ),
            set(),
            progress,
            min_countermodel_size=settings.min_countermodel_size,
        )
        for item in lemma_items:
            key = item.provenance["lemma_id"]
            lemma = entailment_from_record(item.provenance["lemma"])
            lemmas[key] = {"evidence": asdict(lemma)}
            offer(
                Candidate("equational", key, "identity", item.formula),
                {"kind": "lemma_application" if item.evidence.status == "proved" else "identity_mutation",
                 "lemma_id": key},
                item.evidence,
                lemma_id=key,
                detail=item.provenance,
            )
    for formula in short_identities(settings.short_candidates, settings.seed):
        offer(
            Candidate("equational", "small_terms", "identity", formula),
            {"kind": "short_identity"},
        )
    return {"lemmas": lemmas, "proof_parents": own_parents}
