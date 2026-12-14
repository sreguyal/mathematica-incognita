"""Certification — certifier."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from equational.certification.context import EvaluationContext
from equational.certification.evidence import EntailmentCheck
from equational.certification.settings import SolverSettings
from equational.certification.solvers import check_entailment
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.proofs.rewriting import match_identity
from equational.proofs.search import RewriteSearchBudget, find_witness, witness_derivation
from equational.syntax.axioms import axioms
from equational.syntax.formulas import collect_vars, term_node_count
from equational.syntax.identities import validate_identity


@dataclass(frozen=True)
class CertificationSettings:
    max_carrier_size: int = 4
    solver_timeout_ms: int = 300
    proof_steps: int = 12
    proof_states: int = 5000
    proof_extra_nodes: int = 8
    proof_seconds: float = 0.15
    lemma_limit: int = 0
    vampire_timeout_seconds: int = 3
    vampire_mode: str = "casc"

    def __post_init__(self):
        for name in ("max_carrier_size", "solver_timeout_ms", "proof_steps", "proof_states", "proof_extra_nodes",
                     "vampire_timeout_seconds"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_carrier_size < 3 or not isfinite(self.proof_seconds) or self.proof_seconds <= 0:
            raise ValueError("invalid certification bounds")
        if type(self.lemma_limit) is not int or self.lemma_limit < 0:
            raise ValueError("lemma_limit must be a nonnegative integer")
        if self.vampire_mode not in ("vampire", "casc"):
            raise ValueError("vampire_mode must be 'vampire' or 'casc'")


OFFLINE_CERTIFICATION = CertificationSettings(
    max_carrier_size=5, solver_timeout_ms=2000, proof_steps=24,
    proof_states=20000, proof_extra_nodes=16, proof_seconds=.5, lemma_limit=32,
)


def validate_query(premises, conclusion):
    """Bound both search inputs and exhaustively checked submitted examples."""
    for formula in (conclusion, *(a.formula for a in premises)):
        validate_identity(formula)
        if len(collect_vars(formula)) > 4 or max(term_node_count(t) for t in formula[1:]) > 63:
            raise ValueError("checker equations allow at most four variables and 63 nodes per side")


class Certifier:
    def __init__(self, settings=CertificationSettings()):
        self.settings = settings
        self.context = EvaluationContext()
        self.solver_settings = SolverSettings(
            max_carrier_size=settings.max_carrier_size, solver_timeout_ms=settings.solver_timeout_ms,
            vampire_timeout_seconds=settings.vampire_timeout_seconds, vampire_mode=settings.vampire_mode,
        )

    def check(self, premises, conclusion, *, countermodel_only=False):
        """Reuse evidence, then search for entailment or only a finite countermodel."""
        validate_query(premises, conclusion)
        before = len(self.context.evidence)
        settings = replace(self.solver_settings, countermodel_only=countermodel_only)
        result = self.context.check(premises, conclusion, settings, checker=self._search)
        if self.settings.lemma_limit and result.status == "proved" and len(self.context.evidence) > before:
            self.context.unknowns.clear()  # New lemmas can change a bounded search outcome.
        return result

    def _search(self, premises, conclusion, settings, *, model_tables=(), proof=None):
        if settings.countermodel_only:
            return check_entailment(premises, conclusion, settings, model_tables=model_tables)
        result = self._search_basis(premises, conclusion, settings, model_tables=model_tables)
        if result.status != "unresolved" or not self.settings.lemma_limit:
            return result
        # Only reuse results proved from this exact premise scope. In particular,
        # a conditional lemma cannot leak into an unconditional query. Use root
        # evidence only, avoiding exponentially nested serialized support trees.
        lemmas = [c for c in self.context.evidence.values()
                  if c.status == "proved" and c.premises == premises and not c.support
                  and c.conclusion != conclusion and c.conclusion[1] != c.conclusion[2]
                  and c.conclusion not in {a.formula for a in premises}]
        lemmas.sort(key=lambda c: (sum(term_node_count(t) for t in c.conclusion[1:]), c.conclusion))
        lemmas = lemmas[:self.settings.lemma_limit]
        if lemmas:
            prefix = "L"
            while any(a.id.startswith(prefix) for a in premises):
                prefix = "_" + prefix
            extra = axioms(tuple(c.conclusion for c in lemmas), prefix)
            result = self._search_basis(premises + extra, conclusion, settings, model_tables=model_tables)
            if result.status == "proved":
                return EntailmentCheck(premises, conclusion, "proved", "entailed_basis",
                                       support=(result, *lemmas))
            if result.status == "refuted":
                return EntailmentCheck(premises, conclusion, "refuted", result.backend,
                                       countermodel=result.countermodel)
            return EntailmentCheck(premises, conclusion, "unresolved", result.backend,
                                   detail=f"Search with {len(lemmas)} certified lemmas: {result.detail}")
        return result

    def _search_basis(self, premises, conclusion, settings, *, model_tables=()):
        if conclusion[1] == conclusion[2]:
            return EntailmentCheck(premises, conclusion, "proved", "reflexivity")
        for a in premises:
            for reverse in (False, True):
                pattern = ("eq", a.formula[2], a.formula[1]) if reverse else a.formula
                try:
                    substitution = match_identity(pattern, conclusion)
                except ValueError:
                    continue
                proof = EquationalDerivation(conclusion[1:], (RewriteStep(a.id, substitution, reverse=reverse),))
                return EntailmentCheck(premises, conclusion, "proved", "rewrite_replay", proof=proof)
        if premises and all(collect_vars(a.formula[1]) == collect_vars(a.formula[2]) for a in premises):
            budget = RewriteSearchBudget(max_states_per_direction=self.settings.proof_states,
                                       witness_extra_nodes=self.settings.proof_extra_nodes,
                                       witness_timeout_seconds=self.settings.proof_seconds)
            nodes, _, _, _ = find_witness(tuple(a.formula for a in premises), conclusion, budget,
                                           max_steps=self.settings.proof_steps)
            if nodes:
                return EntailmentCheck(premises, conclusion, "proved", "rewrite_replay",
                                       proof=witness_derivation(nodes, premises))
        return check_entailment(premises, conclusion, settings, model_tables=model_tables)
