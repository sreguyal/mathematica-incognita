"""Settings for checker-based exploration diversity experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckerProtocol:
    """Independent explorations with a shared, strictly positive checker quota."""

    repetitions: int = 2
    checker_quota: int = 100
    max_attempts: int = 3
    concurrency: int = 1

    def __post_init__(self):
        for name in ("repetitions", "checker_quota", "max_attempts", "concurrency"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
