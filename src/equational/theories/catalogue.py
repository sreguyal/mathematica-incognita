"""Theories — catalogue."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product

from equational.proofs.search import positive_integer
from equational.syntax.axioms import AxiomKind, AxiomSpec
from equational.syntax.formulas import collect_vars, identity_equivalence_key


@dataclass(frozen=True)
class AxiomShapeBounds:
    """Bounds per side; identities are regular and pairs contain two axioms."""

    max_term_nodes: int = 5
    max_term_depth: int = 2
    min_variables: int = 2
    max_variables: int = 3

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            positive_integer(getattr(self, name), name)
        if not self.min_variables <= self.max_variables <= 3:
            raise ValueError("axiom variables must satisfy 1 <= min <= max <= 3")
        if self.max_term_nodes % 2 == 0:
            raise ValueError("binary axiom node bounds must be odd")


def validate_identity(formula: tuple) -> None:
    def term(value: tuple) -> None:
        if not isinstance(value, tuple) or not value:
            raise ValueError("expected a binary term")
        if value[0] == "var" and len(value) == 2 and isinstance(value[1], str) and value[1]:
            return
        if len(value) != 4 or value[:2] != ("op", "⋆"):
            raise ValueError("enumeration supports only the default binary operation")
        term(value[2])
        term(value[3])

    if not isinstance(formula, tuple) or len(formula) != 3 or formula[0] != "eq":
        raise ValueError("discovery requires one equational target")
    term(formula[1])
    term(formula[2])
    if formula[1] == formula[2] or collect_vars(formula[1]) != collect_vars(formula[2]):
        raise ValueError("discovery requires nonreflexive regular identities")


def identity_id(formula: tuple) -> str:
    return sha256(repr(identity_equivalence_key(formula)).encode()).hexdigest()[:16]


@lru_cache(maxsize=8)
def enumerate_axioms(bounds: AxiomShapeBounds = AxiomShapeBounds()) -> tuple[AxiomSpec, ...]:
    """Remove variable-renaming and equality-reversal duplicates."""
    variables = tuple(("var", name) for name in ("x", "y", "z")[:bounds.max_variables])

    @lru_cache(maxsize=None)
    def terms(nodes: int, depth: int) -> tuple[tuple, ...]:
        if nodes == 1:
            return variables
        if depth < 1:
            return ()
        return tuple(
            ("op", "⋆", left, right)
            for left_nodes in range(1, nodes - 1, 2)
            for left in terms(left_nodes, depth - 1)
            for right in terms(nodes - left_nodes - 1, depth - 1)
        )

    groups = defaultdict(list)
    for nodes in range(1, bounds.max_term_nodes + 1, 2):
        for term in terms(nodes, bounds.max_term_depth):
            support = frozenset(collect_vars(term))
            if len(support) >= bounds.min_variables:
                groups[support].append(term)
    formulas = sorted({
        identity_equivalence_key(("eq", left, right))
        for group in groups.values()
        for left, right in combinations(group, 2)
    })
    return tuple(AxiomSpec(
        id=f"enumerated.{identity_id(formula)}",
        kind=AxiomKind.IDENTITY,
        formula=formula,
        purpose="Enumerated regular binary identity.",
    ) for formula in formulas)


@lru_cache(maxsize=2)
def operation_tables(size: int) -> tuple[tuple[int, ...], ...]:
    if size not in (2, 3):
        raise ValueError("complete model masks support only sizes two and three")
    return tuple(product(range(size), repeat=size * size))


def model_mask(formula: tuple, size: int) -> int:
    """Evaluate every labelled table; compile only validated AST structure.

    Variable names and operation symbols are never interpolated into Python.
    Generated expressions contain only numeric indices and table lookups.
    """
    validate_identity(formula)
    tables = operation_tables(size)
    variables = {name: index for index, name in enumerate(sorted(collect_vars(formula)))}

    def expression(term: tuple) -> str:
        if term[0] == "var":
            return f"v[{variables[term[1]]}]"
        return f"t[({expression(term[2])})*{size}+({expression(term[3])})]"

    source = f"lambda t: all({expression(formula[1])} == {expression(formula[2])} for v in assignments)"
    predicate = eval(source, {
        "__builtins__": {}, "all": all,
        "assignments": tuple(product(range(size), repeat=len(variables))),
    })
    bits = bytearray((len(tables) + 7) // 8)
    for index, table in enumerate(tables):
        if predicate(table):
            bits[index // 8] |= 1 << (index % 8)
    return int.from_bytes(bits, "little")


class AxiomCatalogue:
    """One catalogue shared across targets, with lazily cached axiom masks."""

    def __init__(self, bounds: AxiomShapeBounds = AxiomShapeBounds()) -> None:
        self.bounds = bounds
        self.axioms = enumerate_axioms(bounds)
        self._masks: dict[tuple[tuple, int], int] = {}

    def mask(self, axiom: AxiomSpec, size: int) -> int:
        key = (axiom.formula, size)
        if key not in self._masks:
            self._masks[key] = model_mask(axiom.formula, size)
        return self._masks[key]

    def pairs(self):
        return combinations(self.axioms, 2)

    def common_masks(self, axioms: tuple[AxiomSpec, ...]) -> tuple[int, int]:
        masks = []
        for size in (2, 3):
            common = (1 << len(operation_tables(size))) - 1
            for axiom in axioms:
                common &= self.mask(axiom, size)
            masks.append(common)
        return tuple(masks)
