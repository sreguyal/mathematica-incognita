"""Semantics — countermodels."""

from __future__ import annotations

import cvc5
from cvc5 import Kind
from itertools import product

from equational.semantics.solver_outcomes import SolverBackendError, check_cvc5_result
from equational.syntax.formulas import collect_vars
from equational.syntax.signature import DEFAULT_SIGNATURE


OperationTable = tuple[tuple[int, ...], ...]


class _FixedCarrierQuery:
    """One quantifier-free encoding over an exact finite datatype."""

    def __init__(self, carrier_size: int, solver_timeout_ms: int) -> None:
        if carrier_size < 2:
            raise ValueError("finite-model search needs carrier size two")
        if solver_timeout_ms < 1:
            raise ValueError("finite-model solver timeout must be positive")

        self.term_manager = cvc5.TermManager()
        declaration = self.term_manager.mkDatatypeDecl(
            f"Carrier{carrier_size}"
        )
        for index in range(carrier_size):
            declaration.addConstructor(
                self.term_manager.mkDatatypeConstructorDecl(
                    f"element_{index}"
                )
            )
        self.carrier_sort = self.term_manager.mkDatatypeSort(declaration)
        datatype = self.carrier_sort.getDatatype()
        self.elements = tuple(
            self.term_manager.mkTerm(
                Kind.APPLY_CONSTRUCTOR,
                datatype[index].getTerm(),
            )
            for index in range(carrier_size)
        )
        self.operation = self.term_manager.mkConst(
            self.term_manager.mkFunctionSort(
                (self.carrier_sort, self.carrier_sort),
                self.carrier_sort,
            ),
            "star",
        )
        self.solver = cvc5.Solver(self.term_manager)
        self.solver.setLogic("QF_UFDT")
        self.solver.setOption("produce-models", "true")
        self.solver.setOption("tlimit-per", str(solver_timeout_ms))

    def _term(self, term: tuple, assignment: dict[str, object]):
        if term[0] == "var":
            return assignment[term[1]]
        if term[0] == "op":
            expected_symbol = DEFAULT_SIGNATURE.operations[0].symbol
            if term[1] != expected_symbol or len(term) != 4:
                raise ValueError(
                    "finite-model search found an unknown operation"
                )
            return self.term_manager.mkTerm(
                Kind.APPLY_UF,
                self.operation,
                self._term(term[2], assignment),
                self._term(term[3], assignment),
            )
        raise ValueError(f"unsupported finite-model term {term!r}")

    def _formula(self, formula: tuple, assignment: dict[str, object]):
        kind = formula[0]
        if kind == "eq":
            return self.term_manager.mkTerm(
                Kind.EQUAL,
                self._term(formula[1], assignment),
                self._term(formula[2], assignment),
            )
        if kind == "not":
            return self.term_manager.mkTerm(
                Kind.NOT,
                self._formula(formula[1], assignment),
            )
        if kind in {"and", "or", "impl"}:
            connective = {
                "and": Kind.AND,
                "or": Kind.OR,
                "impl": Kind.IMPLIES,
            }[kind]
            return self.term_manager.mkTerm(
                connective,
                self._formula(formula[1], assignment),
                self._formula(formula[2], assignment),
            )
        raise ValueError(f"unsupported finite-model formula {formula!r}")

    def _and(self, formulas: tuple[object, ...]):
        if not formulas:
            return self.term_manager.mkBoolean(True)
        if len(formulas) == 1:
            return formulas[0]
        return self.term_manager.mkTerm(Kind.AND, *formulas)


    def universally_holds(self, formula: tuple):
        variable_names = tuple(sorted(collect_vars(formula)))
        instances = tuple(
            self._formula(
                formula,
                dict(zip(variable_names, values)),
            )
            for values in product(
                self.elements,
                repeat=len(variable_names),
            )
        )
        return self._and(instances)


    def find_countermodel(
        self,
        *,
        premises: tuple[tuple, ...],
        conclusion: tuple,
    ) -> OperationTable | None:
        """Find a model of the premises that falsifies the conclusion."""

        for premise in premises:
            self.solver.assertFormula(self.universally_holds(premise))
        self.solver.assertFormula(self.term_manager.mkTerm(
            Kind.NOT,
            self.universally_holds(conclusion),
        ))
        return self._check_and_decode()

    def _check_and_decode(self) -> OperationTable | None:
        result = check_cvc5_result(
            self.solver,
            context=(
                "cvc5 fixed-carrier model search at carrier size "
                f"{len(self.elements)}"
            ),
        )
        if result.isUnsat():
            return None

        try:
            return tuple(
                tuple(
                    self._element_index(self.solver.getValue(
                        self.term_manager.mkTerm(
                            Kind.APPLY_UF,
                            self.operation,
                            left,
                            right,
                        )
                    ))
                    for right in self.elements
                )
                for left in self.elements
            )
        except SolverBackendError:
            raise
        except Exception as exc:
            raise SolverBackendError(
                "cvc5 fixed-carrier model decoding failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _element_index(self, value) -> int:
        for index, element in enumerate(self.elements):
            if value == element:
                return index
        raise SolverBackendError(
            f"cvc5 returned value outside finite carrier: {value}"
        )




def find_countermodel(
    *,
    premises: tuple[tuple, ...],
    conclusion: tuple,
    carrier_size: int,
    solver_timeout_ms: int,
) -> OperationTable | None:
    """Return a finite model of ``premises`` falsifying ``conclusion``."""

    return _FixedCarrierQuery(
        carrier_size,
        solver_timeout_ms,
    ).find_countermodel(
        premises=premises,
        conclusion=conclusion,
    )
