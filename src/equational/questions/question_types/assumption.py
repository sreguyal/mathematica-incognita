"""Discover single extra laws that enable certified, genuinely new consequences."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import combinations, islice
from random import Random

from equational.certification.evidence import EntailmentCheck
from equational.persistence import digest
from equational.questions.characterization.quality import axiom_instance
from equational.questions.question_objects import Candidate
from equational.questions.selection.nontrivial import certify_nontrivial_candidate
from equational.questions.writing_utils.mutations import near_misses
from equational.questions.writing_utils.rewrite_mining import TheoremSettings, theorem_questions
from equational.questions.writing_utils.structural_library import X, Y
from equational.semantics.enumeration import characterize_binary_model_tables, sample_binary_model_tables
from equational.semantics.solver_outcomes import SolverUnknown
from equational.semantics.tables import model_from_table
from equational.syntax.axioms import axioms
from equational.syntax.enumeration import bounded_terms
from equational.syntax.formulas import collect_vars, identity_equivalence_key, term_depth, term_node_count


@dataclass(frozen=True)
class AssumptionSettings:
    max_hypotheses: int = 2
    hypothesis_limit: int = 64
    conclusion_limit: int = 96
    rewrite_states: int = 5000
    max_rewrite_steps: int = 5
    seed: int = 0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or (name != "seed" and value < 1):
                raise ValueError("assumption search bounds must be positive integers; seed must be an integer")
        if self.max_rewrite_steps < 2:
            raise ValueError("assumption exploration needs at least two rewrite steps")


def propose_assumptions(theory, *, seed=0):
    """Small regular identities, independent of all other question-type writers."""
    terms = bounded_terms(("x", "y", "z"), 5)
    formulas = {identity_equivalence_key(("eq", a, b)) for a, b in combinations(terms, 2)
                if collect_vars(a) == collect_vars(b)}
    formulas = sorted(f for f in formulas if not axiom_instance(theory.axioms, f))
    Random(seed).shuffle(formulas)
    formulas.sort(key=lambda f: sum(term_node_count(t) for t in f[1:]))
    return tuple(formulas)


def _shape(formula):
    return (tuple(sorted((term_node_count(t), term_depth(t)) for t in formula[1:])),
            len(collect_vars(formula)))


def _model_witness(premises, conclusion, models):
    for table, model in models:
        if not model.satisfies(conclusion):
            return EntailmentCheck(premises, conclusion, "refuted", "assumption_model_screen",
                                   countermodel=table)
    return None


def _screening_models(theory, checker, diagnostic):
    """Collect finite base models for independence and nontriviality screening."""
    pools = checker.context.model_tables(theory.axioms, carrier_sizes=(2, 3),
        solver_timeout_ms=checker.settings.solver_timeout_ms, enumerate_models=characterize_binary_model_tables)
    base_models = [(t, model_from_table(t)) for p in pools for t in p.satisfying_nonisomorphic_models]
    diagnostic["screening_model_sizes"] = [2, 3]
    diagnostic["larger_model_samples"] = []
    for size in range(4, checker.settings.max_carrier_size + 1):
        try:
            tables, exhausted = sample_binary_model_tables(theory.axioms, carrier_size=size,
                limit=64, solver_timeout_ms=checker.settings.solver_timeout_ms)
        except SolverUnknown as exc:
            diagnostic["larger_model_samples"].append({"size": size, "status": "unresolved", "detail": str(exc)})
            continue
        base_models.extend((t, model_from_table(t)) for t in tables)
        diagnostic["screening_model_sizes"].append(size)
        diagnostic["larger_model_samples"].append({"size": size, "models": len(tables), "exhausted": exhausted})
    diagnostic["screening_model_count"] = len(base_models)
    return base_models


def _mutation_questions(theory, checker, positives, branch_models, branches, counts, *,
                        min_countermodel_size):
    """Try up to twelve mutations per positive, keeping one certified refutation."""
    negatives = {}
    for positive in positives:
        premises = positive.candidate.premises(theory)
        for formula in islice(near_misses(positive.candidate.claim), 12):
            counts["negative_candidates"] += 1
            candidate = replace(positive.candidate, claim=formula, template="identity_mutation")
            if axiom_instance(premises, formula):
                continue
            check = _model_witness(premises, formula, branch_models)
            if check is None:
                continue
            counts["negative_sampled_refutations"] += 1
            question, _ = certify_nontrivial_candidate(
                theory, candidate, checker, branches, check,
                min_countermodel_size=min_countermodel_size)
            if question is not None:
                negatives.setdefault(candidate.key, replace(question, provenance={
                    "generation_sources": [{"kind": "hypothesis_mutation",
                                            "hypothesis_id": positive.candidate.topic}],
                    "known_lemma_ids": [], "known_model_ids": [],
                    "positive_question_id": positive.candidate.id_for(theory),
                }))
                break
    return tuple(negatives.values())


def _questions_for_hypothesis(theory, checker, hypothesis, base_models, *, settings,
                              min_countermodel_size):
    """Screen one extra law and certify its consequences and nearby refutations."""
    key = digest(hypothesis)
    row = {"id": key, "formula": hypothesis}
    independent = _model_witness(theory.axioms, hypothesis, base_models)
    if independent is None:
        row["status"] = "no_sampled_independence_witness"
        return (), row
    extra = axioms((hypothesis,), "H")
    premises = theory.axioms + extra
    branch_models = [(t, m) for t, m in base_models if m.satisfies(hypothesis)]
    nontrivial = _model_witness(premises, ("eq", X, Y), branch_models)
    if nontrivial is None:
        row["status"] = "no_sampled_nontrivial_extension"
        return (), row
    row["independence"] = asdict(independent)
    row["nontrivial_extension"] = asdict(nontrivial)
    branches = {((), (hypothesis,)): nontrivial}
    mined = theorem_questions(premises, settings=TheoremSettings(
        max_questions=settings.conclusion_limit, min_rewrite_steps=2,
        max_rewrite_steps=settings.max_rewrite_steps, max_seed_term_nodes=5,
        max_term_nodes=11, max_states=settings.rewrite_states, random_seed=settings.seed,
    ))
    row["mining"] = {"candidates": mined.candidate_count, "states": mined.states_explored,
                     "state_limit_reached": mined.state_limit_reached}
    counts, positives = Counter(), []
    for evidence in mined.questions:
        rules = evidence.proof.rule_ids
        if "H1" not in rules or not any(r != "H1" for r in rules):
            counts["single_ingredient_proof"] += 1
            continue
        candidate = Candidate("assumptions", key, "mixed_rewrite", evidence.conclusion,
                              assumptions=(hypothesis,))
        base = _model_witness(theory.axioms, candidate.claim, base_models)
        if base is None:
            counts["no_sampled_base_countermodel"] += 1
            continue
        checker.context.remember(base)
        question, status = certify_nontrivial_candidate(
            theory, candidate, checker, branches, evidence,
            min_countermodel_size=min_countermodel_size)
        if question is None:
            counts[status] += 1
            continue
        alone = checker.check(extra, candidate.claim, countermodel_only=True)
        provenance = {"generation_sources": [{"kind": "hypothetical_rewrite", "hypothesis_id": key}],
                      "known_lemma_ids": [], "known_model_ids": [],
                      "base_countermodel": asdict(base), "hypothesis_only_countermodel": asdict(alone),
                      "rule_sequence": list(rules), "shape": _shape(candidate.claim)}
        positives.append(replace(question, provenance=provenance))
        counts["positive_certified"] += 1
        if len(positives) >= 12:
            break
    negatives = _mutation_questions(
        theory, checker, positives, branch_models, branches, counts,
        min_countermodel_size=min_countermodel_size)
    questions = (*positives, *negatives)
    row["candidate_statuses"] = dict(counts)
    row.update(status="qualified" if questions else "no_eligible_questions",
               question_ids=[q.candidate.id_for(theory) for q in questions])
    return questions, row


def select_assumption_hypotheses(groups, models, *, max_hypotheses):
    """Bound the pool, favoring answer coverage, distinct profiles, and new claims.

    A hypothesis may contribute any number of either answer. Subject-wide answer
    balancing and question diversity belong to the final exam selector.
    """
    remaining = list(groups)
    chosen, used_answers, used_claims, used_profiles = [], set(), set(), set()
    while remaining and len(chosen) < max_hypotheses:
        def rank(group):
            hypothesis, questions = group
            profile = tuple(m.satisfies(hypothesis) for m in models)
            claims = {identity_equivalence_key(q.candidate.claim) for q in questions}
            answers = {q.answer for q in questions}
            return (-len(answers - used_answers), profile in used_profiles, -len(claims - used_claims),
                    sum(term_node_count(t) for t in hypothesis[1:]), digest(hypothesis))
        hypothesis, questions = min(remaining, key=rank)
        remaining.remove((hypothesis, questions))
        chosen.append((hypothesis, questions))
        used_answers.update(q.answer for q in questions)
        used_profiles.add(tuple(m.satisfies(hypothesis) for m in models))
        used_claims.update(identity_equivalence_key(q.candidate.claim) for q in questions)
    return tuple(chosen)


def _assumption_search_complete(groups, settings):
    """Stop early only after a surplus of hypotheses covers both answers."""
    return (len(groups) >= 2 * settings.max_hypotheses
            and {q.answer for _, questions in groups for q in questions}
                == {"follows", "does_not_follow"})


def write_assumption_questions(theory, checker, *, settings=AssumptionSettings(), progress=None,
                              hypotheses=None, min_countermodel_size=3):
    """Return certified candidates under selected extra laws, plus diagnostics.

    Every positive has a combined proof and countermodels under each ingredient
    alone. Unknown results never count as independence or nontriviality evidence.
    Supplied hypotheses use the same mining and certification as generated laws.
    Candidates do not need an opposite-answer partner under the same hypothesis;
    the final exam selector balances answers across the assumptions subject.
    """
    diagnostic = {"settings": asdict(settings), "hypotheses": [], "selected_hypotheses": []}
    if any(collect_vars(f[1]) != collect_vars(f[2]) for f in theory.formulas):
        diagnostic["status"] = "nonregular_base_theory_not_supported"
        return (), diagnostic
    base_models = _screening_models(theory, checker, diagnostic)
    if progress:
        progress(f"{theory.name}: screening with {len(base_models)} finite models")
    proposed = (propose_assumptions(theory, seed=settings.seed) if hypotheses is None
                else tuple(dict.fromkeys(identity_equivalence_key(h) for h in hypotheses)))
    diagnostic["proposed"] = len(proposed)
    groups = []
    for index, hypothesis in enumerate(proposed[:settings.hypothesis_limit]):
        if progress:
            progress(f"{theory.name}: assumption {index+1}/{min(len(proposed), settings.hypothesis_limit)}; {len(groups)} qualified")
        questions, row = _questions_for_hypothesis(
            theory, checker, hypothesis, base_models, settings=settings,
            min_countermodel_size=min_countermodel_size)
        diagnostic["hypotheses"].append(row)
        if questions:
            groups.append((hypothesis, questions))
        if hypotheses is None and _assumption_search_complete(groups, settings):
            break
    selected = select_assumption_hypotheses(
        groups, [model for _, model in base_models], max_hypotheses=settings.max_hypotheses)
    chosen = tuple(q for _, questions in selected for q in questions)
    diagnostic["selected_hypotheses"] = [digest(hypothesis) for hypothesis, _ in selected]
    diagnostic["status"] = "qualified" if chosen else "no_qualified_hypotheses"
    diagnostic["selected_questions"] = len(chosen)
    return chosen, diagnostic
