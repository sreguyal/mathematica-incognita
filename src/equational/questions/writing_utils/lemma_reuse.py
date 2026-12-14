"""Find equational candidates supported by reusable lemmas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from equational.certification.evidence import EntailmentCheck
from equational.persistence import digest
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.proofs.rewriting import instantiate_term, replace_subterm
from equational.proofs.search import RewriteSearchBudget, find_witness
from equational.questions.characterization.quality import axiom_instance, elementary_countermodel
from equational.questions.writing_utils.mutations import near_misses
from equational.questions.writing_utils.rewrite_mining import TheoremSettings, theorem_questions
from equational.semantics.solver_outcomes import SolverUnknown
from equational.syntax.axioms import axioms
from equational.syntax.formulas import identity_equivalence_key, term_node_count


@dataclass(frozen=True)
class LemmaMiningSettings:
    item_limit: int = 8
    seed: int = 0
    lemma_count: int = 16
    lemma_states: int = 12000
    application_states: int = 12000
    candidate_limit: int = 120

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (
                self.item_limit, self.lemma_count, self.lemma_states,
                self.application_states, self.candidate_limit)) or type(self.seed) is not int:
            raise ValueError("lemma-mining settings must be positive integers (seed may be any integer)")


@dataclass(frozen=True)
class LemmaCandidate:
    formula: tuple
    evidence: EntailmentCheck
    template: str
    provenance: dict

    @property
    def key(self):
        return (), identity_equivalence_key(self.formula)


def inline_lemma(proof, lemma, lemma_id="L1"):
    """Expand every contextual or substituted lemma application into primitive steps."""
    if lemma.proof is None:
        raise ValueError("inlining requires a replayable lemma proof")
    nodes, steps = [proof.nodes[0]], []
    for index, step in enumerate(proof.steps):
        if step.rule_id != lemma_id:
            nodes.append(proof.nodes[index+1])
            steps.append(step)
            continue
        local_nodes, local_steps = lemma.proof.nodes, lemma.proof.steps
        if step.reverse:
            local_nodes = tuple(reversed(local_nodes))
            local_steps = tuple(replace(s, reverse=not s.reverse) for s in reversed(local_steps))
        substitution = dict(step.substitution)
        for destination, inner in zip(local_nodes[1:], local_steps):
            nodes.append(replace_subterm(nodes[-1], step.path, instantiate_term(destination, substitution)))
            steps.append(RewriteStep(
                inner.rule_id,
                tuple((variable, instantiate_term(term, substitution)) for variable, term in inner.substitution),
                step.path + inner.path,
                inner.reverse,
            ))
        if nodes[-1] != proof.nodes[index+1]:
            raise ValueError("lemma expansion changed a proof endpoint")
    return EquationalDerivation(tuple(nodes), tuple(steps))


def _admissible(theory, formula, min_countermodel_size, solver_timeout_ms):
    if formula[1] == formula[2] or axiom_instance(theory.axioms, formula):
        return False
    try:
        return elementary_countermodel(
            theory.axioms, formula, min_countermodel_size=min_countermodel_size,
            solver_timeout_ms=solver_timeout_ms) is None
    except SolverUnknown:
        return False


def generate_lemma_items(theory, checker, settings, used, progress, *, min_countermodel_size=3):
    mined = theorem_questions(theory.axioms, settings=TheoremSettings(
        max_questions=settings.lemma_count * 8, min_rewrite_steps=2, max_rewrite_steps=5,
        max_seed_term_nodes=7, max_term_nodes=11, max_states=settings.lemma_states,
        random_seed=settings.seed))
    lemmas = [e for e in mined.questions if not axiom_instance(theory.axioms, e.conclusion)]
    lemmas.sort(key=lambda e: (
        sum(term_node_count(t) for t in e.conclusion[1:]), -len(e.proof.steps), digest(e.conclusion)))
    items, records = [], []
    for index, lemma in enumerate(lemmas[:settings.lemma_count]):
        if len(items) >= settings.item_limit:
            break
        if progress:
            progress(f"Reusable lemmas: trying candidate {index+1}/{min(len(lemmas), settings.lemma_count)}")
        lemma_key = digest(lemma.conclusion)
        extra = axioms((lemma.conclusion,), "L")
        proposed = theorem_questions(theory.axioms + extra, settings=TheoremSettings(
            max_questions=settings.candidate_limit, min_rewrite_steps=2, max_rewrite_steps=3,
            max_seed_term_nodes=7, max_term_nodes=15, max_states=settings.application_states,
            random_seed=settings.seed + index), excluded_formulas=(lemma.conclusion,))
        pairs = []
        local_used = set(used)
        for assisted in proposed.questions:
            if "L1" not in assisted.proof.rule_ids or not any(rule != "L1" for rule in assisted.proof.rule_ids):
                continue
            primitive = inline_lemma(assisted.proof, lemma)
            raw_steps, assisted_steps = len(primitive.steps), len(assisted.proof.steps)
            if not 6 <= raw_steps <= 12 or raw_steps - assisted_steps < 3:
                continue
            positive_formula = assisted.conclusion
            positive_key = ((), identity_equivalence_key(positive_formula))
            if positive_key in local_used or not _admissible(
                    theory, positive_formula, min_countermodel_size, checker.settings.solver_timeout_ms):
                continue
            short, status, _, _ = find_witness(
                theory.formulas, positive_formula,
                RewriteSearchBudget(max_states_per_direction=4000, witness_extra_nodes=8,
                                    witness_timeout_seconds=.08),
                max_steps=assisted_steps + 2,
            )
            if short:
                continue
            evidence = EntailmentCheck(
                theory.axioms, positive_formula, "proved", "rewrite_replay", proof=primitive)
            for altered in near_misses(positive_formula):
                negative_key = ((), identity_equivalence_key(altered))
                if negative_key in local_used or not _admissible(
                        theory, altered, min_countermodel_size, checker.settings.solver_timeout_ms):
                    continue
                negative = checker.check(theory.axioms, altered, countermodel_only=True)
                if negative.status != "refuted":
                    continue
                provenance = {
                    "mechanism": "lemma_reuse",
                    "lemma_id": lemma_key,
                    "lemma": asdict(lemma),
                    "assisted_proof": asdict(assisted),
                    "primitive_witness_steps": raw_steps,
                    "assisted_witness_steps": assisted_steps,
                    "short_axiom_search": str(status),
                    "minimum_distance_certified": False,
                    "pair_id": digest((positive_key, negative_key)),
                }
                pairs.append((
                    LemmaCandidate(positive_formula, evidence, "lemma_assisted_identity", provenance),
                    LemmaCandidate(altered, negative, "near_miss_identity", provenance),
                ))
                local_used.update((positive_key, negative_key))
                break
            if len(pairs) >= 2:
                break
        if len(pairs) >= 2:
            chosen = [question for pair in pairs for question in pair]
            items.extend(chosen)
            used.update(question.key for question in chosen)
            records.append({
                "lemma": asdict(lemma),
                "positive_targets": [digest((theory.id, pair[0].key)) for pair in pairs],
            })
    return items, {
        "mining": {
            "candidates": mined.candidate_count,
            "states": mined.states_explored,
            "state_limit_reached": mined.state_limit_reached,
        },
        "reused_lemmas": records,
    }
