"""Experiments — config."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    compression_tokens: int = 500
    guide_max_tokens: int = 700
    repetitions: int = 3
    max_attempts: int = 3
    seed: int = 0
    include_baseline: bool = True
    guide_pairing: str = "own_model"
    plots: bool = True
    exploration_mode: str = "exploration"

    def __post_init__(self):
        if self.exploration_mode not in ("exploration", "cheatsheet", "derive"):
            raise ValueError("exploration_mode must be exploration, cheatsheet, or derive")
        for key in ("repetitions", "max_attempts"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"protocol {key} must be a positive integer")
        if type(self.compression_tokens) is not int or self.compression_tokens < 1:
            raise ValueError("protocol compression_tokens must be a positive integer")
        if type(self.guide_max_tokens) is not int or self.guide_max_tokens < 1:
            raise ValueError("protocol guide_max_tokens must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("protocol seed must be an integer")
        if type(self.include_baseline) is not bool:
            raise ValueError("protocol include_baseline must be a boolean")
        if type(self.plots) is not bool:
            raise ValueError("protocol plots must be a boolean")
        if self.guide_pairing not in ("own_model", "all"):
            raise ValueError("guide_pairing must be own_model or all")
