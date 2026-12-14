"""Syntax — signature."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OperationSpec:
    """One operation symbol in a universal-algebra signature."""

    symbol: str
    arity: int
    name: str

    def __post_init__(self) -> None:
        if not self.symbol or not self.name:
            raise ValueError("operation symbol and name must be nonempty")
        if self.arity < 0:
            raise ValueError("operation arity must be nonnegative")


@dataclass(frozen=True)
class SignatureSpec:
    """A one-sorted functional signature with no primitive relations."""

    id: str
    carrier: str
    operations: tuple[OperationSpec, ...]

    def __post_init__(self) -> None:
        if not self.id or not self.carrier:
            raise ValueError("signature id and carrier must be nonempty")
        if not self.operations:
            raise ValueError("a signature must declare at least one operation")
        symbols = tuple(operation.symbol for operation in self.operations)
        if len(symbols) != len(set(symbols)):
            raise ValueError("operation symbols must be unique")

    def operation(self, symbol: str) -> OperationSpec:
        try:
            return next(
                operation
                for operation in self.operations
                if operation.symbol == symbol
            )
        except StopIteration as exc:
            raise ValueError(
                f"operation {symbol!r} is not declared in the signature"
            ) from exc

    @property
    def display(self) -> str:
        pieces = []
        for operation in self.operations:
            domain = "×".join([self.carrier] * operation.arity) or "1"
            pieces.append(f"{operation.symbol}:{domain}→{self.carrier}")
        return f"⟨{self.carrier}; {', '.join(pieces)}⟩"


DEFAULT_SIGNATURE = SignatureSpec(
    id="one_binary_operation",
    carrier="S",
    operations=(OperationSpec(symbol="⋆", arity=2, name="star"),),
)
