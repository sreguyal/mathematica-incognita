"""Checks for structured CVC5 and stage outcomes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cvc5

from equational.semantics.solver_outcomes import BoundedSearchExhausted
from equational.semantics.solver_outcomes import SolverBackendError
from equational.semantics.solver_outcomes import SolverResourceLimit
from equational.semantics.solver_outcomes import SolverTimedOut
from equational.semantics.solver_outcomes import SolverUnknown
from equational.semantics.solver_outcomes import check_cvc5_result


class _FakeResult:

    def __init__(self, state: str, explanation=None) -> None:
        self.state = state
        self.explanation = explanation

    def isSat(self) -> bool:
        return self.state == "sat"

    def isUnsat(self) -> bool:
        return self.state == "unsat"

    def isUnknown(self) -> bool:
        return self.state == "unknown"

    def getUnknownExplanation(self):
        return self.explanation


class _FakeSolver:

    def __init__(self, value) -> None:
        self.value = value

    def checkSat(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class SolverOutcomeTests(unittest.TestCase):

    def test_sat_and_unsat_results_are_returned(self):
        for state in ("sat", "unsat"):
            result = _FakeResult(state)
            self.assertIs(
                check_cvc5_result(_FakeSolver(result), context="test"),
                result,
            )

    def test_unknown_explanations_have_distinct_types(self):
        cases = (
            (cvc5.UnknownExplanation.TIMEOUT, SolverTimedOut),
            (cvc5.UnknownExplanation.RESOURCEOUT, SolverResourceLimit),
            (cvc5.UnknownExplanation.MEMOUT, SolverResourceLimit),
            (cvc5.UnknownExplanation.INCOMPLETE, SolverUnknown),
        )
        for explanation, expected in cases:
            with self.subTest(explanation=explanation):
                with self.assertRaises(expected) as caught:
                    check_cvc5_result(
                        _FakeSolver(_FakeResult("unknown", explanation)),
                        context="test query",
                    )
                self.assertEqual(caught.exception.explanation, explanation.name)

    def test_backend_failure_is_not_solver_unknown(self):
        with self.assertRaises(SolverBackendError):
            check_cvc5_result(
                _FakeSolver(RuntimeError("backend failed")),
                context="test query",
            )



if __name__ == "__main__":
    unittest.main()
