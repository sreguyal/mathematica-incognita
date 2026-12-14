"""Semantics — enumeration."""

from __future__ import annotations

import cvc5
import json
from cvc5 import Kind
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import permutations, product

from equational.semantics.countermodels import OperationTable
from equational.semantics.finite_models import FiniteModel
from equational.semantics.profiles import profile_binary_models
from equational.semantics.solver_outcomes import SolverBackendError, check_cvc5_result
from equational.semantics.tables import (
    binary_arguments_are_essential,
    canonical_binary_table,
    model_from_table,
)
from equational.syntax.axioms import AxiomSpec
from equational.syntax.formulas import collect_vars
from equational.syntax.signature import DEFAULT_SIGNATURE


@dataclass(frozen=True)
class ModelTableCharacterization:
    """All fixed-size models of one theory, modulo carrier relabeling."""

    public_axioms: tuple[AxiomSpec, ...]
    carrier_size: int
    satisfying_model_count: int
    both_arguments_essential_model_count: int
    satisfying_nonisomorphic_models: tuple[OperationTable, ...]
    both_arguments_essential_nonisomorphic_models: tuple[
        OperationTable, ...
    ]
    backend: str
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if self.carrier_size < 2:
            raise ValueError("model-table characterization needs size two")
        if not self.public_axioms:
            raise ValueError("model-table characterization needs public axioms")
        if not all(isinstance(axiom, AxiomSpec) for axiom in self.public_axioms):
            raise ValueError("model-table axioms must be AxiomSpec values")
        axiom_ids = tuple(axiom.id for axiom in self.public_axioms)
        if len(axiom_ids) != len(set(axiom_ids)):
            raise ValueError("model-table axiom ids must be unique")
        if not self.backend.strip():
            raise ValueError("model-table characterization needs a backend")
        if not (
            0
            <= self.both_arguments_essential_model_count
            <= self.satisfying_model_count
        ):
            raise ValueError("model-table counts are inconsistent")

        satisfying = self.satisfying_nonisomorphic_models
        essential = self.both_arguments_essential_nonisomorphic_models
        if satisfying != tuple(sorted(set(satisfying))):
            raise ValueError("satisfying model tables must be sorted and unique")
        if essential != tuple(sorted(set(essential))):
            raise ValueError("essential model tables must be sorted and unique")
        if not set(essential) <= set(satisfying):
            raise ValueError("essential model tables must satisfy the theory")
        for table in satisfying:
            if (
                len(table) != self.carrier_size
                or canonical_binary_table(table) != table
            ):
                raise ValueError(
                    "model-table characterization requires canonical tables"
                )
        if any(not binary_arguments_are_essential(table) for table in essential):
            raise ValueError("essential model list contains a one-sided table")
        if self.satisfying_model_count != sum(
            len(_table_orbit(table)) for table in satisfying
        ):
            raise ValueError("satisfying model count does not match table orbits")
        if self.both_arguments_essential_model_count != sum(
            len(_table_orbit(table)) for table in essential
        ):
            raise ValueError("essential model count does not match table orbits")
        if any(
            not model_from_table(table).satisfies(axiom.formula)
            for table in satisfying
            for axiom in self.public_axioms
        ):
            raise ValueError("characterized model table violates a public axiom")

        payload = (
            "exact-binary-model-characterization-v1",
            self.carrier_size,
            satisfying,
        )
        object.__setattr__(
            self,
            "fingerprint",
            sha256(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        )

    @property
    def nonisomorphic_model_count(self) -> int:
        return len(self.satisfying_nonisomorphic_models)

    def models(self) -> tuple[FiniteModel, ...]:
        """Return finite models in the deterministic table order."""

        return tuple(
            model_from_table(table)
            for table in self.satisfying_nonisomorphic_models
        )


def characterize_binary_model_tables(
    public_axioms: tuple[AxiomSpec, ...],
    *,
    carrier_sizes: tuple[int, ...] = (2, 3, 4, 5),
    solver_timeout_ms: int = 60_000,
) -> tuple[ModelTableCharacterization, ...]:
    """Exactly enumerate theory models at each requested carrier size.

    Sizes two and three reuse direct table enumeration. Sizes four and five
    use a fixed-carrier cvc5 encoding, returning only after cvc5 proves that
    the final blocked search is unsatisfiable.
    """

    _validate_inputs(public_axioms, carrier_sizes, solver_timeout_ms)
    results = []
    for carrier_size in carrier_sizes:
        if carrier_size in {2, 3}:
            results.append(_direct_characterization(
                public_axioms,
                carrier_size,
            ))
        else:
            results.append(_cvc5_characterization(
                public_axioms,
                carrier_size,
                solver_timeout_ms,
            ))
    return tuple(results)


def sample_binary_model_tables(public_axioms, *, carrier_size, limit=64, solver_timeout_ms=2000):
    """Return a bounded sample and an exhaustion flag, never an exact-model profile."""
    _validate_inputs(public_axioms, (carrier_size,), solver_timeout_ms)
    if type(limit) is not int or limit < 1:
        raise ValueError("model sample limit must be a positive integer")
    return _Cvc5ModelTableEnumerator(public_axioms, carrier_size, solver_timeout_ms).enumerate(
        max_nonisomorphic_models=limit)


def find_essential_binary_model(public_axioms, *, carrier_size, solver_timeout_ms=2000):
    """Find one fixed-size model in which both operation arguments matter.

    Absence is exact for the requested carrier size. Solver timeouts are raised
    as ``SolverUnknown`` rather than being mistaken for nonexistence.
    """
    _validate_inputs(public_axioms, (carrier_size,), solver_timeout_ms)
    if carrier_size in {2, 3}:
        models = profile_binary_models(
            public_axioms,
            carrier_size=carrier_size,
            require_both_arguments_essential=True,
        ).both_arguments_essential_nonisomorphic_models
        return models[0] if models else None
    tables, _ = _Cvc5ModelTableEnumerator(
        public_axioms,
        carrier_size,
        solver_timeout_ms,
        require_both_arguments_essential=True,
    ).enumerate(max_nonisomorphic_models=1)
    return tables[0] if tables else None


def _validate_inputs(
    public_axioms: tuple[AxiomSpec, ...],
    carrier_sizes: tuple[int, ...],
    solver_timeout_ms: int,
) -> None:
    _validate_axiom_basis(public_axioms)
    if (
        not isinstance(carrier_sizes, tuple)
        or not carrier_sizes
        or carrier_sizes != tuple(sorted(set(carrier_sizes)))
        or any(size not in {2, 3, 4, 5} for size in carrier_sizes)
    ):
        raise ValueError(
            "model-table carrier sizes must be a sorted unique subset of 2..5"
        )
    if solver_timeout_ms < 1:
        raise ValueError("model-table solver timeout must be positive")


def _validate_axiom_basis(public_axioms: tuple[AxiomSpec, ...]) -> None:
    if not isinstance(public_axioms, tuple) or not public_axioms:
        raise ValueError("model-table characterization needs public axioms")
    if not all(isinstance(axiom, AxiomSpec) for axiom in public_axioms):
        raise ValueError("model-table axioms must be AxiomSpec values")
    axiom_ids = tuple(axiom.id for axiom in public_axioms)
    if len(axiom_ids) != len(set(axiom_ids)):
        raise ValueError("model-table axiom ids must be unique")
    operation = DEFAULT_SIGNATURE.operations[0]
    if len(DEFAULT_SIGNATURE.operations) != 1 or operation.arity != 2:
        raise ValueError(
            "model-table characterization currently requires one binary op"
        )


def _direct_characterization(
    public_axioms: tuple[AxiomSpec, ...],
    carrier_size: int,
) -> ModelTableCharacterization:
    profile = profile_binary_models(
        public_axioms,
        carrier_size=carrier_size,
        require_both_arguments_essential=False,
    )
    return ModelTableCharacterization(
        public_axioms=public_axioms,
        carrier_size=carrier_size,
        satisfying_model_count=profile.satisfying_model_count,
        both_arguments_essential_model_count=(
            profile.both_arguments_essential_model_count
        ),
        satisfying_nonisomorphic_models=(
            profile.satisfying_nonisomorphic_models
        ),
        both_arguments_essential_nonisomorphic_models=(
            profile.both_arguments_essential_nonisomorphic_models
        ),
        backend="direct_table_enumeration",
    )


def _cvc5_characterization(
    public_axioms: tuple[AxiomSpec, ...],
    carrier_size: int,
    solver_timeout_ms: int,
) -> ModelTableCharacterization:
    enumerator = _Cvc5ModelTableEnumerator(
        public_axioms,
        carrier_size,
        solver_timeout_ms,
    )
    tables, exhausted = enumerator.enumerate()
    if not exhausted:
        raise SolverBackendError(
            "exact model-table characterization stopped before exhaustion"
        )
    essential = tuple(
        table for table in tables if binary_arguments_are_essential(table)
    )
    return ModelTableCharacterization(
        public_axioms=public_axioms,
        carrier_size=carrier_size,
        satisfying_model_count=sum(
            len(_table_orbit(table)) for table in tables
        ),
        both_arguments_essential_model_count=sum(
            len(_table_orbit(table)) for table in essential
        ),
        satisfying_nonisomorphic_models=tables,
        both_arguments_essential_nonisomorphic_models=essential,
        backend="cvc5_fixed_carrier_orbit_blocking",
    )


class _Cvc5ModelTableEnumerator:
    """Enumerate complete tables while blocking each isomorphism orbit."""

    def __init__(
        self,
        public_axioms: tuple[AxiomSpec, ...],
        carrier_size: int,
        solver_timeout_ms: int,
        *,
        require_both_arguments_essential: bool = False,
    ) -> None:
        self.public_axioms = public_axioms
        self.carrier_size = carrier_size
        self.term_manager = cvc5.TermManager()
        declaration = self.term_manager.mkDatatypeDecl(
            f"CharacterizationCarrier{carrier_size}"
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
        self.solver.setOption("incremental", "true")
        self.solver.setOption("tlimit-per", str(solver_timeout_ms))
        for axiom in public_axioms:
            self.solver.assertFormula(self._universally_holds(axiom.formula))
        if require_both_arguments_essential:
            left_changes = tuple(
                self.term_manager.mkTerm(
                    Kind.DISTINCT,
                    self._operation_value(first, right),
                    self._operation_value(second, right),
                )
                for right in range(carrier_size)
                for first in range(carrier_size)
                for second in range(first + 1, carrier_size)
            )
            right_changes = tuple(
                self.term_manager.mkTerm(
                    Kind.DISTINCT,
                    self._operation_value(left, first),
                    self._operation_value(left, second),
                )
                for left in range(carrier_size)
                for first in range(carrier_size)
                for second in range(first + 1, carrier_size)
            )
            self.solver.assertFormula(self._and((
                self._or(left_changes),
                self._or(right_changes),
            )))

    def enumerate(
        self,
        *,
        max_nonisomorphic_models: int | None = None,
    ) -> tuple[tuple[OperationTable, ...], bool]:
        tables: list[OperationTable] = []
        seen: set[OperationTable] = set()
        while True:
            result = check_cvc5_result(
                self.solver,
                context=(
                    "cvc5 exhaustive model-table characterization at "
                    f"carrier size {self.carrier_size}"
                ),
            )
            if result.isUnsat():
                return tuple(sorted(tables)), True

            table = self._decode_table()
            model = model_from_table(table)
            if not all(
                model.satisfies(axiom.formula)
                for axiom in self.public_axioms
            ):
                raise SolverBackendError(
                    "decoded characterization table violates a public axiom"
                )
            orbit = _table_orbit(table)
            canonical = min(orbit)
            if canonical in seen:
                raise SolverBackendError(
                    "cvc5 returned a previously blocked model-table orbit"
                )
            seen.add(canonical)
            tables.append(canonical)
            if (
                max_nonisomorphic_models is not None
                and len(tables) >= max_nonisomorphic_models
            ):
                return tuple(sorted(tables)), False
            self.solver.assertFormula(self.term_manager.mkTerm(
                Kind.NOT,
                self._or(tuple(
                    self._is_exact_table(relabeled)
                    for relabeled in orbit
                )),
            ))

    def _term(self, term: tuple, assignment: dict[str, object]):
        if term[0] == "var":
            return assignment[term[1]]
        if term[0] == "op":
            expected_symbol = DEFAULT_SIGNATURE.operations[0].symbol
            if term[1] != expected_symbol or len(term) != 4:
                raise ValueError(
                    "model-table characterization found an unknown operation"
                )
            return self.term_manager.mkTerm(
                Kind.APPLY_UF,
                self.operation,
                self._term(term[2], assignment),
                self._term(term[3], assignment),
            )
        raise ValueError(f"unsupported model-table term {term!r}")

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
        raise ValueError(f"unsupported model-table formula {formula!r}")

    def _universally_holds(self, formula: tuple):
        variable_names = tuple(sorted(collect_vars(formula)))
        instances = tuple(
            self._formula(formula, dict(zip(variable_names, values)))
            for values in product(
                self.elements,
                repeat=len(variable_names),
            )
        )
        return self._and(instances)

    def _is_exact_table(self, table: OperationTable):
        return self._and(tuple(
            self.term_manager.mkTerm(
                Kind.EQUAL,
                self._operation_value(left, right),
                self.elements[table[left][right]],
            )
            for left in range(self.carrier_size)
            for right in range(self.carrier_size)
        ))

    def _and(self, formulas: tuple[object, ...]):
        if not formulas:
            return self.term_manager.mkBoolean(True)
        if len(formulas) == 1:
            return formulas[0]
        return self.term_manager.mkTerm(Kind.AND, *formulas)

    def _or(self, formulas: tuple[object, ...]):
        if not formulas:
            return self.term_manager.mkBoolean(False)
        if len(formulas) == 1:
            return formulas[0]
        return self.term_manager.mkTerm(Kind.OR, *formulas)

    def _operation_value(self, left: int, right: int):
        return self.term_manager.mkTerm(
            Kind.APPLY_UF,
            self.operation,
            self.elements[left],
            self.elements[right],
        )

    def _decode_table(self) -> OperationTable:
        try:
            return tuple(
                tuple(
                    self._element_index(self.solver.getValue(
                        self._operation_value(left, right)
                    ))
                    for right in range(self.carrier_size)
                )
                for left in range(self.carrier_size)
            )
        except SolverBackendError:
            raise
        except Exception as exc:
            raise SolverBackendError(
                "cvc5 model-table decoding failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _element_index(self, value) -> int:
        for index, element in enumerate(self.elements):
            if value == element:
                return index
        raise SolverBackendError(
            f"cvc5 returned value outside finite carrier: {value}"
        )


def _table_orbit(table: OperationTable) -> tuple[OperationTable, ...]:
    size = len(table)
    relabelings = set()
    for permutation in permutations(range(size)):
        transformed = [[0] * size for _ in range(size)]
        for left in range(size):
            for right in range(size):
                transformed[permutation[left]][permutation[right]] = (
                    permutation[table[left][right]]
                )
        relabelings.add(tuple(tuple(row) for row in transformed))
    return tuple(sorted(relabelings))
