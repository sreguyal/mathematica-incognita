"""Semantics — finite models."""

from __future__ import annotations

from dataclasses import dataclass

from equational.syntax.formulas import _all_assignments, collect_vars


@dataclass(frozen=True)
class FiniteModel:
    """A finite interpretation over the carrier ``range(size)``."""

    size: int
    operation_tables: dict[str, dict[tuple[int, ...], int]]

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("finite-model size must be positive")

    def evaluate_term(self, term: tuple, assignment: dict[str, int]) -> int:
        if term[0] == "var":
            return assignment[term[1]]
        if term[0] == "op":
            arguments = tuple(
                self.evaluate_term(argument, assignment)
                for argument in term[2:]
            )
            return self.operation_tables[term[1]][arguments]
        raise ValueError(f"unknown term kind {term[0]!r}")

    def evaluate_formula(
        self,
        formula: tuple,
        assignment: dict[str, int],
    ) -> bool:
        kind = formula[0]
        if kind == "eq":
            return self.evaluate_term(
                formula[1], assignment
            ) == self.evaluate_term(formula[2], assignment)
        if kind == "not":
            return not self.evaluate_formula(formula[1], assignment)
        if kind == "impl":
            return (
                not self.evaluate_formula(formula[1], assignment)
                or self.evaluate_formula(formula[2], assignment)
            )
        if kind == "and":
            return self.evaluate_formula(
                formula[1], assignment
            ) and self.evaluate_formula(formula[2], assignment)
        if kind == "or":
            return self.evaluate_formula(
                formula[1], assignment
            ) or self.evaluate_formula(formula[2], assignment)
        raise ValueError(f"unsupported formula kind {kind!r}")

    def satisfies(self, formula: tuple) -> bool:
        variables = sorted(collect_vars(formula))
        return all(
            self.evaluate_formula(formula, assignment)
            for assignment in _all_assignments(variables, self.size)
        )
