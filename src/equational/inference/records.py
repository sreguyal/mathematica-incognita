"""Inference — records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class BudgetUnit(str, Enum):
    """Units supported by the provider-neutral output budget."""

    TOKENS = "tokens"
    CHARACTERS = "characters"


@dataclass(frozen=True)
class OutputBudget:
    """A maximum response size for an external model invocation."""

    limit: int
    unit: BudgetUnit

    def __post_init__(self) -> None:
        if (
            not isinstance(self.limit, int)
            or isinstance(self.limit, bool)
            or self.limit < 1
        ):
            raise ValueError("output budget limit must be positive")
        if not isinstance(self.unit, BudgetUnit):
            raise ValueError("output budget unit must be a BudgetUnit")


class RequestKind(str, Enum):
    """The role of one request in an exploration evaluation."""

    CHEATSHEET = "cheatsheet"
    BASELINE_ANSWER = "baseline_answer"
    ASSISTED_ANSWER = "assisted_answer"


@dataclass(frozen=True)
class ModelRequest:
    """A prompt or explicit chat history, with optional function tools and cap."""

    kind: RequestKind
    prompt: str
    output_budget: OutputBudget | None = None
    messages: tuple[dict, ...] | None = None
    tools: tuple[dict, ...] = ()
    tool_choice: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RequestKind):
            raise ValueError("model request kind must be a RequestKind")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("model request prompt must be nonempty")
        if self.output_budget is not None and not isinstance(
            self.output_budget, OutputBudget,
        ):
            raise ValueError("model request output budget must be an OutputBudget or None")
        if self.messages is not None and (
            not isinstance(self.messages, tuple) or not self.messages
            or any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool")
                   for m in self.messages)
        ):
            raise ValueError("chat messages must be a nonempty tuple of role-tagged messages")
        if not isinstance(self.tools, tuple) or any(
            not isinstance(t, dict) or t.get("type") != "function" or not isinstance(t.get("function"), dict)
            for t in self.tools
        ):
            raise ValueError("tools must be a tuple of function definitions")
        if self.tool_choice not in (None, "auto", "none") or (self.tool_choice is not None and not self.tools):
            raise ValueError("tool_choice requires tools and must be auto or none")
