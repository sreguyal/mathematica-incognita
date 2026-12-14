"""Proofs — records."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewriteStep:
    """Apply one identity instance at a path inside the current term."""

    rule_id: str
    substitution: tuple[tuple[str, tuple], ...]
    path: tuple[int, ...] = ()
    reverse: bool = False

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("rewrite rule id must be nonempty")
        variables = [variable for variable, _ in self.substitution]
        if len(variables) != len(set(variables)):
            raise ValueError("rewrite substitution variables must be unique")
        if any(index < 0 for index in self.path):
            raise ValueError("rewrite path indices must be nonnegative")


@dataclass(frozen=True)
class EquationalDerivation:
    """A serial rewrite proof whose rules may include earlier lemmas."""

    nodes: tuple[tuple, ...]
    steps: tuple[RewriteStep, ...]

    def __post_init__(self) -> None:
        if len(self.nodes) != len(self.steps) + 1 or not self.steps:
            raise ValueError(
                "an equational derivation needs one more node than steps"
            )

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(step.rule_id for step in self.steps)
