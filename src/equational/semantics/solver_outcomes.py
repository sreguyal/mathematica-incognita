"""Semantics — solver outcomes."""

from __future__ import annotations

import cvc5
from typing import Any


class SolverOutcomeError(RuntimeError):
    """Base class for structured non-successful solver outcomes."""


class BoundedSearchExhausted(SolverOutcomeError):
    """A finite encoded search has no satisfying candidate."""


class SolverUnknown(SolverOutcomeError):
    """A solver returned unknown for a non-resource-specific reason."""

    def __init__(self, context: str, explanation: str) -> None:
        self.context = context
        self.explanation = explanation
        super().__init__(f"{context} returned unknown ({explanation})")


class SolverResourceLimit(SolverUnknown):
    """A solver stopped after exhausting a non-time resource."""

    def __init__(self, context: str, explanation: str) -> None:
        self.context = context
        self.explanation = explanation
        SolverOutcomeError.__init__(
            self,
            f"{context} reached a resource limit ({explanation})",
        )


class SolverTimedOut(SolverResourceLimit):
    """A solver stopped after reaching its time limit."""

    def __init__(self, context: str, explanation: str) -> None:
        self.context = context
        self.explanation = explanation
        SolverOutcomeError.__init__(
            self,
            f"{context} timed out ({explanation})",
        )


class SolverBackendError(SolverOutcomeError):
    """A solver invocation or result inspection failed unexpectedly."""


_RESOURCE_EXPLANATIONS = frozenset({
    cvc5.UnknownExplanation.RESOURCEOUT,
    cvc5.UnknownExplanation.MEMOUT,
    cvc5.UnknownExplanation.INTERRUPTED,
})


def check_cvc5_result(solver: Any, *, context: str):
    """Return a SAT/UNSAT result or raise one structured solver outcome."""

    if not context:
        raise ValueError("a CVC5 check needs a nonempty context")
    try:
        result = solver.checkSat()
        is_sat = result.isSat()
        is_unsat = result.isUnsat()
        is_unknown = result.isUnknown()
    except Exception as exc:
        raise SolverBackendError(
            f"{context} failed: {type(exc).__name__}: {exc}"
        ) from exc

    if is_sat or is_unsat:
        return result
    if not is_unknown:
        raise SolverBackendError(
            f"{context} returned an unclassified result: {result}"
        )

    try:
        explanation = result.getUnknownExplanation()
    except Exception as exc:
        raise SolverBackendError(
            f"{context} unknown explanation failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    explanation_name = getattr(explanation, "name", str(explanation))
    if explanation == cvc5.UnknownExplanation.TIMEOUT:
        raise SolverTimedOut(context, explanation_name)
    if explanation in _RESOURCE_EXPLANATIONS:
        raise SolverResourceLimit(context, explanation_name)
    raise SolverUnknown(context, explanation_name)
