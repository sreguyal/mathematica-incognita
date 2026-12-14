"""Inference — policy."""

from __future__ import annotations

from dataclasses import dataclass

from equational.inference.execution import ModelExecutionSettings
from equational.inference.openrouter import OpenRouterReasoning, ReasoningEffort


@dataclass(frozen=True)
class ModelPolicy:
    max_tokens: int = 10000
    reasoning: str | None = "medium"
    concurrency: int = 24
    family: str | None = None
    token_encoding: str = "o200k_base"

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.max_tokens, self.concurrency)):
            raise ValueError("model token ceiling and concurrency must be positive integers")
        if self.reasoning is not None:
            ReasoningEffort(self.reasoning)
        if self.family is not None and (not isinstance(self.family, str) or not self.family.strip()):
            raise ValueError("model family must be a nonempty string or null")
        if not isinstance(self.token_encoding, str) or not self.token_encoding:
            raise ValueError("receiver token encoding must be specified")

    @property
    def execution(self):
        reasoning = None if self.reasoning is None else OpenRouterReasoning(effort=ReasoningEffort(self.reasoning), exclude=False)
        return ModelExecutionSettings(self.concurrency, reasoning)
