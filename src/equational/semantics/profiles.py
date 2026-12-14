"""Semantics — profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256

from equational.semantics.countermodels import OperationTable
from equational.semantics.tables import (
    _canonical_binary_tables,
    _isomorphism_class_size,
    binary_arguments_are_essential,
    canonical_binary_table,
    model_fingerprint,
    model_from_table,
)
from equational.syntax.axioms import AxiomSpec


@dataclass(frozen=True)
class SemanticModelProfile:
    """Exact finite-model counts, representatives, and semantic fingerprint."""

    carrier_size: int
    satisfying_model_count: int
    both_arguments_essential_model_count: int
    require_both_arguments_essential: bool
    satisfying_nonisomorphic_models: tuple[OperationTable, ...]
    both_arguments_essential_nonisomorphic_models: tuple[
        OperationTable, ...
    ]
    model_fingerprints: tuple[str, ...] = field(init=False)
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if self.carrier_size not in {2, 3}:
            raise ValueError("semantic profiles support carrier sizes 2 and 3")
        if not isinstance(self.require_both_arguments_essential, bool):
            raise ValueError("essentiality requirement must be a boolean")
        if not (
            0
            <= self.both_arguments_essential_model_count
            <= self.satisfying_model_count
        ):
            raise ValueError("semantic model counts are inconsistent")
        satisfying = self.satisfying_nonisomorphic_models
        essential = self.both_arguments_essential_nonisomorphic_models
        if satisfying != tuple(sorted(set(satisfying))):
            raise ValueError("satisfying model representatives must be sorted")
        if essential != tuple(sorted(set(essential))):
            raise ValueError("essential model representatives must be sorted")
        if not set(essential) <= set(satisfying):
            raise ValueError("essential models must satisfy the theory")
        for table in satisfying:
            if (
                len(table) != self.carrier_size
                or canonical_binary_table(table) != table
            ):
                raise ValueError(
                    "semantic profiles require canonical fixed-size tables"
                )
        if any(not binary_arguments_are_essential(table) for table in essential):
            raise ValueError("essential model profile contains a one-sided table")

        fingerprints = tuple(model_fingerprint(table) for table in satisfying)
        object.__setattr__(self, "model_fingerprints", fingerprints)
        payload = (
            "binary-model-profile-v1",
            self.carrier_size,
            fingerprints,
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
    def qualifying_nonisomorphic_models(self) -> tuple[OperationTable, ...]:
        return (
            self.both_arguments_essential_nonisomorphic_models
            if self.require_both_arguments_essential
            else self.satisfying_nonisomorphic_models
        )

    @property
    def satisfying_nonisomorphic_model_count(self) -> int:
        return len(self.satisfying_nonisomorphic_models)

    @property
    def nonisomorphic_model_count(self) -> int:
        return len(self.qualifying_nonisomorphic_models)


@lru_cache(maxsize=None)
def _profile_tables(
    formulas: tuple[tuple, ...],
    carrier_size: int,
) -> tuple[
    int,
    int,
    tuple[OperationTable, ...],
    tuple[OperationTable, ...],
]:
    satisfying = []
    essential = []
    satisfying_count = 0
    essential_count = 0
    for table in _canonical_binary_tables(carrier_size):
        model = model_from_table(table)
        if not all(model.satisfies(formula) for formula in formulas):
            continue
        orbit_size = _isomorphism_class_size(table)
        satisfying.append(table)
        satisfying_count += orbit_size
        if binary_arguments_are_essential(table):
            essential.append(table)
            essential_count += orbit_size
    return (
        satisfying_count,
        essential_count,
        tuple(satisfying),
        tuple(essential),
    )


def profile_binary_models(
    axioms: tuple[AxiomSpec, ...],
    *,
    carrier_size: int,
    require_both_arguments_essential: bool = True,
) -> SemanticModelProfile:
    """Exactly profile binary models at carrier size two or three."""

    if carrier_size not in {2, 3}:
        raise ValueError("binary model sampling supports carrier sizes 2 and 3")
    if not isinstance(require_both_arguments_essential, bool):
        raise ValueError("essentiality requirement must be a boolean")
    formulas = tuple(sorted(
        {axiom.formula for axiom in axioms},
        key=repr,
    ))
    satisfying_count, essential_count, satisfying, essential = (
        _profile_tables(formulas, carrier_size)
    )
    return SemanticModelProfile(
        carrier_size=carrier_size,
        satisfying_model_count=satisfying_count,
        both_arguments_essential_model_count=essential_count,
        require_both_arguments_essential=require_both_arguments_essential,
        satisfying_nonisomorphic_models=satisfying,
        both_arguments_essential_nonisomorphic_models=essential,
    )


def enumerate_satisfying_binary_tables(
    axioms: tuple[AxiomSpec, ...],
    *,
    carrier_size: int,
    require_both_arguments_essential: bool = True,
) -> tuple[OperationTable, ...]:
    """Exactly enumerate qualifying nonisomorphic size-two/three models."""

    return profile_binary_models(
        axioms,
        carrier_size=carrier_size,
        require_both_arguments_essential=require_both_arguments_essential,
    ).qualifying_nonisomorphic_models
