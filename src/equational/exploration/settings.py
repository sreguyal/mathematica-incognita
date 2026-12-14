"""Settings for a single theory investigation."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ExplorationSettings:
    checker_quota: int = 0
    max_attempts: int = 3
    mode: str = "exploration"

    def __post_init__(self):
        if self.mode not in ("exploration", "cheatsheet", "derive"):
            raise ValueError("exploration mode must be exploration, cheatsheet, or derive")
        if type(self.checker_quota) is not int or self.checker_quota < 0:
            raise ValueError("checker_quota must be a nonnegative integer")
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
