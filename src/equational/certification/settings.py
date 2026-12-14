"""Certification — settings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverSettings:
    """Per-query entailment backends and solver budgets."""

    max_carrier_size: int = 5
    solver_timeout_ms: int = 10_000
    vampire_timeout_seconds: int = 3
    vampire_mode: str = "casc"
    countermodel_only: bool = False

    def __post_init__(self) -> None:
        if self.max_carrier_size < 3:
            raise ValueError("certification includes size-two/three model searches")
        if min(self.solver_timeout_ms, self.vampire_timeout_seconds) < 1:
            raise ValueError("certification solver budgets must be positive")
        if type(self.vampire_timeout_seconds) is not int or self.vampire_mode not in ("vampire", "casc"):
            raise ValueError("Vampire needs an integer timeout and mode 'vampire' or 'casc'")
        if type(self.countermodel_only) is not bool:
            raise ValueError("countermodel_only must be Boolean")
