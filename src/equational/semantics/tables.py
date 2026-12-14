"""Semantics — tables."""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product

from equational.semantics.countermodels import OperationTable
from equational.semantics.finite_models import FiniteModel
from equational.syntax.signature import DEFAULT_SIGNATURE


def _validate_binary_table(table: OperationTable) -> int:
    size = len(table)
    if size == 0 or any(len(row) != size for row in table):
        raise ValueError("a finite binary-operation table must be square")
    if any(entry not in range(size) for row in table for entry in row):
        raise ValueError("table entries must belong to its carrier")
    return size


def model_from_table(table: OperationTable) -> FiniteModel:
    """Build the default binary-operation model for one square table."""

    size = _validate_binary_table(table)
    operation_symbol = DEFAULT_SIGNATURE.operations[0].symbol
    return FiniteModel(
        size=size,
        operation_tables={
            operation_symbol: {
                (left, right): table[left][right]
                for left in range(size)
                for right in range(size)
            }
        },
    )


def table_from_model(model: FiniteModel) -> OperationTable:
    """Extract the default binary-operation table from a finite model."""

    operation_symbol = DEFAULT_SIGNATURE.operations[0].symbol
    operation = model.operation_tables[operation_symbol]
    return tuple(
        tuple(operation[(left, right)] for right in range(model.size))
        for left in range(model.size)
    )


def _relabel_binary_table(
    table: OperationTable,
    permutation: tuple[int, ...],
) -> OperationTable:
    size = _validate_binary_table(table)
    if tuple(sorted(permutation)) != tuple(range(size)):
        raise ValueError("carrier relabeling must be a permutation")
    transformed = [[0] * size for _ in range(size)]
    for left in range(size):
        for right in range(size):
            transformed[permutation[left]][permutation[right]] = (
                permutation[table[left][right]]
            )
    return tuple(tuple(row) for row in transformed)


@lru_cache(maxsize=None)
def canonical_binary_table(table: OperationTable) -> OperationTable:
    """Canonicalize a binary table up to carrier relabeling."""

    size = _validate_binary_table(table)
    return min(
        _relabel_binary_table(table, permutation)
        for permutation in permutations(range(size))
    )


@lru_cache(maxsize=None)
def binary_argument_essentiality(
    table: OperationTable,
) -> tuple[bool, bool]:
    """Return whether the left and right operation inputs are essential."""

    size = _validate_binary_table(table)
    left_is_essential = any(
        table[first][right] != table[second][right]
        for right in range(size)
        for first in range(size)
        for second in range(first + 1, size)
    )
    right_is_essential = any(
        table[left][first] != table[left][second]
        for left in range(size)
        for first in range(size)
        for second in range(first + 1, size)
    )
    return left_is_essential, right_is_essential


def binary_arguments_are_essential(table: OperationTable) -> bool:
    """Return whether both operation inputs are essential."""

    return all(binary_argument_essentiality(table))


def model_fingerprint(table: OperationTable) -> str:
    """Hash one binary model independently of carrier labels."""

    canonical = canonical_binary_table(table)
    payload = (
        "binary-model-v1",
        DEFAULT_SIGNATURE.id,
        len(canonical),
        canonical,
    )
    return sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


@lru_cache(maxsize=None)
def _canonical_binary_tables(carrier_size: int) -> tuple[OperationTable, ...]:
    if carrier_size not in {2, 3}:
        raise ValueError("binary model sampling supports carrier sizes 2 and 3")
    representatives = []
    for entries in product(
        range(carrier_size),
        repeat=carrier_size * carrier_size,
    ):
        table = tuple(
            entries[row * carrier_size:(row + 1) * carrier_size]
            for row in range(carrier_size)
        )
        if table == canonical_binary_table(table):
            representatives.append(table)
    return tuple(representatives)


@lru_cache(maxsize=None)
def _isomorphism_class_size(table: OperationTable) -> int:
    size = _validate_binary_table(table)
    return len({
        _relabel_binary_table(table, permutation)
        for permutation in permutations(range(size))
    })
