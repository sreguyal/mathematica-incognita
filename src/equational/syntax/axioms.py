"""Syntax — axioms."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from equational.syntax.formulas import formula_repr


class AxiomKind(str, Enum):
    IDENTITY = "identity"
    QUASI_IDENTITY = "quasi_identity"


def _is_equation(formula: tuple) -> bool:
    return bool(formula) and formula[0] == "eq"


def _is_equation_conjunction(formula: tuple) -> bool:
    if _is_equation(formula):
        return True
    return (
        bool(formula)
        and formula[0] == "and"
        and _is_equation_conjunction(formula[1])
        and _is_equation_conjunction(formula[2])
    )


@dataclass(frozen=True)
class AxiomSpec:
    id: str
    kind: AxiomKind
    formula: tuple
    purpose: str

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("axiom id must be nonempty")
        if self.kind is AxiomKind.IDENTITY and not _is_equation(self.formula):
            raise ValueError("an identity axiom must be an equation")
        if self.kind is AxiomKind.QUASI_IDENTITY and not (
            bool(self.formula)
            and self.formula[0] == "impl"
            and _is_equation_conjunction(self.formula[1])
            and _is_equation(self.formula[2])
        ):
            raise ValueError(
                "a quasi-identity must have an equational premise and conclusion"
            )

    @property
    def statement(self) -> str:
        return formula_repr(self.formula)


def axioms(formulas, prefix="A"):
    return tuple(AxiomSpec(f"{prefix}{i}", AxiomKind.IDENTITY, f, "")
                 for i, f in enumerate(formulas, 1))
