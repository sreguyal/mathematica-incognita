"""Estimate question difficulty from proof length or finite countermodel rarity."""

from __future__ import annotations

from dataclasses import replace

from equational.proofs.search import RewriteSearchBudget, complete_rewrite_node_bound, find_witness
from equational.questions.characterization.quality import elementary_countermodel
from equational.semantics.enumeration import characterize_binary_model_tables
from equational.semantics.solver_outcomes import SolverUnknown


def _proof_estimate(question, *, minimum_rewrite_steps=None,
                    rewrite_states=20_000, rewrite_seconds=.5):
    proof = question.evidence.proof
    upper = len(proof.steps) if proof is not None else None
    if minimum_rewrite_steps is not None:
        if upper is not None and upper < minimum_rewrite_steps:
            return {"kind": "rewrite_proof", "status": "below_threshold",
                    "rewrite_steps": upper, "rewrite_steps_lower_bound": None,
                    "interpretation": "A checked proof is shorter than the configured minimum."}
        formulas = tuple(axiom.formula for axiom in question.evidence.premises)
        try:
            node_bound = complete_rewrite_node_bound(
                formulas, question.candidate.expanded, minimum_rewrite_steps - 1)
        except ValueError:
            status = "unsupported_nonregular_rewriting"
        else:
            witness, search_status, _, _ = find_witness(
                formulas, question.candidate.expanded,
                RewriteSearchBudget(max_states_per_direction=rewrite_states,
                                    witness_extra_nodes=0,
                                    witness_timeout_seconds=rewrite_seconds),
                max_steps=minimum_rewrite_steps - 1,
                max_term_nodes=node_bound)
            if witness is not None:
                return {"kind": "rewrite_proof", "status": "below_threshold",
                        "rewrite_steps": upper,
                        "shorter_witness_steps": len(witness) - 1,
                        "rewrite_steps_lower_bound": None,
                        "interpretation": "A checked bounded search found a proof below the configured minimum."}
            if search_status == "exhausted_within_bounds":
                return {"kind": "rewrite_proof", "status": "certified_lower_bound",
                        "rewrite_steps": upper,
                        "rewrite_steps_lower_bound": minimum_rewrite_steps,
                        "interpretation": "Complete bounded search excluded every shorter rewrite proof."}
            status = search_status
        return {"kind": "rewrite_proof", "status": status,
                "rewrite_steps": upper, "rewrite_steps_lower_bound": None,
                "interpretation": "Rewrite lower-bound search was inconclusive."}
    if proof is None:
        return {
            "kind": "rewrite_proof",
            "status": "unavailable",
            "rewrite_steps": None,
            "rewrite_steps_lower_bound": None,
            "interpretation": "No explicit rewrite proof was recovered for this proved question.",
        }
    return {
        "kind": "rewrite_proof",
        "status": "estimated",
        "rewrite_steps": upper,
        "rewrite_steps_lower_bound": None,
        "interpretation": "Length of one checked proof; not a certified minimum rewrite distance.",
    }


def _countermodel_estimate(question, pools, max_carrier_size):
    per_size = []
    checked = countermodels = 0
    smallest = None
    for pool in pools:
        models = pool.models()
        failures = sum(not model.satisfies(question.candidate.expanded) for model in models)
        checked += len(models)
        countermodels += failures
        if failures and smallest is None:
            smallest = pool.carrier_size
        per_size.append({
            "carrier_size": pool.carrier_size,
            "nonisomorphic_models_checked": len(models),
            "nonisomorphic_countermodels": failures,
        })
    return {
        "kind": "finite_countermodel_rarity",
        "status": "estimated" if countermodels else "no_countermodel_within_bound",
        "max_carrier_size": max_carrier_size,
        "smallest_countermodel_size": smallest,
        "nonisomorphic_models_checked": checked,
        "nonisomorphic_countermodels": countermodels,
        "models_per_countermodel": checked / countermodels if countermodels else None,
        "per_carrier_size": per_size,
        "interpretation": (
            "Exact counts over nonisomorphic finite models through the carrier-size bound; "
            "rarer countermodels give a larger models-per-countermodel estimate."
        ),
    }


def annotate_witness_difficulty(questions, *, min_rewrite_steps=3, min_countermodel_size=3,
                                rewrite_states=20_000, rewrite_seconds=.5,
                                solver_timeout_ms=2000):
    """Check admission lower bounds independently of cached certificate sizes."""
    if type(min_rewrite_steps) is not int or min_rewrite_steps < 1:
        raise ValueError("minimum rewrite steps must be a positive integer")
    if type(min_countermodel_size) is not int or not 2 <= min_countermodel_size <= 5:
        raise ValueError("minimum countermodel size must be an integer in 2..5")
    annotated = []
    for question in questions:
        if question.answer == "follows":
            difficulty = _proof_estimate(
                question, minimum_rewrite_steps=min_rewrite_steps,
                rewrite_states=rewrite_states, rewrite_seconds=rewrite_seconds)
        else:
            difficulty = {
                "kind": "finite_countermodel_witness",
                "countermodel_size": len(question.evidence.countermodel),
                "countermodel_size_lower_bound": None,
            }
            try:
                small = elementary_countermodel(
                    question.evidence.premises, question.candidate.expanded,
                    min_countermodel_size=min_countermodel_size,
                    solver_timeout_ms=solver_timeout_ms)
            except SolverUnknown as exc:
                difficulty.update(status="unresolved", interpretation=str(exc))
            else:
                if small is not None:
                    difficulty.update(
                        status="below_threshold", smallest_countermodel_size=small["carrier_size"],
                        smaller_countermodel=small["table"],
                        interpretation="Exhaustive finite checks found a countermodel below the configured minimum.")
                else:
                    difficulty.update(
                        status="certified_lower_bound",
                        countermodel_size_lower_bound=min_countermodel_size,
                        excluded_countermodel_sizes=list(range(2, min_countermodel_size)),
                        interpretation="Exhaustive finite checks excluded every smaller countermodel; the saved witness size is an upper bound.")
        provenance = dict(question.provenance)
        provenance["difficulty"] = difficulty
        annotated.append(replace(question, provenance=provenance))
    return tuple(annotated)


def annotate_difficulty(theory, questions, *, max_carrier_size=5, solver_timeout_ms=60_000,
                        enumerate_models=characterize_binary_model_tables):
    """Attach private difficulty estimates to certified questions.

    Positive estimates use the available checked rewrite witness. Negative
    estimates exactly enumerate nonisomorphic models satisfying the question's
    premises at every carrier size from two through ``max_carrier_size``.
    Model spaces are shared by questions with identical premise scopes.
    """
    questions = tuple(questions)
    if type(max_carrier_size) is not int or not 2 <= max_carrier_size <= 5:
        raise ValueError("difficulty carrier bound must be an integer from 2 through 5")
    if type(solver_timeout_ms) is not int or solver_timeout_ms < 1:
        raise ValueError("difficulty solver timeout must be a positive integer")
    if any(q.evidence.premises != q.candidate.premises(theory) for q in questions):
        raise ValueError("difficulty estimation needs questions certified for this theory")

    sizes = tuple(range(2, max_carrier_size + 1))
    pools_by_premises = {}
    annotated = []
    for question in questions:
        if question.answer == "follows":
            difficulty = _proof_estimate(question)
        else:
            premises = question.evidence.premises
            if premises not in pools_by_premises:
                pools_by_premises[premises] = enumerate_models(
                    premises, carrier_sizes=sizes, solver_timeout_ms=solver_timeout_ms)
            difficulty = _countermodel_estimate(
                question, pools_by_premises[premises], max_carrier_size)
        provenance = dict(question.provenance)
        provenance["difficulty"] = difficulty
        annotated.append(replace(question, provenance=provenance))
    return tuple(annotated)
