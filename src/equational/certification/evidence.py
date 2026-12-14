"""Certification — evidence."""

from __future__ import annotations

from dataclasses import dataclass

from equational.certification.vampire import szs_status
from equational.proofs.records import EquationalDerivation
from equational.proofs.rewriting import replay_equational_derivation
from equational.semantics.tables import model_from_table
from equational.syntax.axioms import AxiomSpec
from equational.syntax.formulas import identity_equivalence_key
from equational.syntax.tptp import axioms_to_tptp_problem, formula_to_tptp


@dataclass(frozen=True)
class EntailmentCheck:
    """One exact query with proof evidence, a replayed countermodel, or unknown.

    CVC5 UNSAT and Vampire output are retained backend evidence. Only explicit
    rewrite proofs and finite countermodels are independently replayed here.
    """

    premises: tuple[AxiomSpec, ...]
    conclusion: tuple
    status: str
    backend: str
    countermodel: tuple[tuple[int, ...], ...] | None = None
    proof: EquationalDerivation | None = None
    prover_input: str | None = None
    prover_output: str | None = None
    detail: str | None = None
    support: tuple[EntailmentCheck, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"proved", "refuted", "unresolved"} or not self.backend:
            raise ValueError("invalid entailment check status or backend")
        if self.conclusion[0] != "eq" or len({a.id for a in self.premises}) != len(self.premises):
            raise ValueError("entailment checks need an identity and unique premises")
        problem = axioms_to_tptp_problem(tuple(a.formula for a in self.premises), formula_to_tptp(self.conclusion))
        if self.prover_input is not None and self.prover_input != problem:
            raise ValueError("entailment evidence belongs to a different query")
        if self.status == "refuted":
            if self.countermodel is None:
                raise ValueError("refutation requires a countermodel")
            model = model_from_table(self.countermodel)
            if not all(model.satisfies(a.formula) for a in self.premises) or model.satisfies(self.conclusion):
                raise ValueError("entailment countermodel failed replay")
        elif self.countermodel is not None:
            raise ValueError("only refuted checks may contain countermodels")
        if self.proof is not None:
            if self.status != "proved":
                raise ValueError("rewrite proofs require proved status")
            replay_equational_derivation(self.conclusion, self.proof, {a.id: a.formula for a in self.premises})
        if self.status == "proved" and self.proof is None:
            transferred = False
            if self.backend == "identity_normalization" and len(self.support) == 1:
                source, = self.support
                transferred = (
                    source.status == "proved"
                    and identity_equivalence_key(source.conclusion) == identity_equivalence_key(self.conclusion)
                    and {identity_equivalence_key(a.formula) for a in source.premises}
                    == {identity_equivalence_key(a.formula) for a in self.premises}
                )
            if self.backend == "entailed_basis" and self.support:
                source, *replacements = self.support
                available = {a.formula for a in self.premises}
                transferred = (
                    source.status == "proved" and source.conclusion == self.conclusion
                    and all(c.status == "proved" and c.premises == self.premises for c in replacements)
                    and all(a.formula in available | {c.conclusion for c in replacements}
                            for a in source.premises)
                )
            valid = (
                self.backend == "reflexivity" and self.conclusion[1] == self.conclusion[2]
                or self.backend == "cvc5" and self.prover_input == problem and self.prover_output == "unsat"
                or self.backend == "vampire" and self.prover_input == problem
                and self.prover_output is not None and szs_status(self.prover_output) == "Theorem"
                or transferred
            )
            if not valid:
                raise ValueError("proved entailment needs matching positive evidence")
        if self.status == "unresolved" and not self.detail:
            raise ValueError("unresolved entailment needs a reason")
        if self.support and (self.status != "proved" or self.backend not in {"entailed_basis", "identity_normalization"} or self.proof is not None):
            raise ValueError("supporting checks require a proved basis-transfer inference")


def replayable(check):
    return (check.status == "proved" and (check.proof is not None or check.backend == "reflexivity"
            or (check.backend in ("identity_normalization", "entailed_basis")
                and bool(check.support) and all(replayable(c) for c in check.support))))
