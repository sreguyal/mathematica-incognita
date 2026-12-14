"""Named algebraic laws used to characterize theories and write questions."""

from __future__ import annotations

from equational.syntax.signature import DEFAULT_SIGNATURE


_X, _Y, _Z, _W = (("var", name) for name in "xyzw")


def binary_laws(operation):
    """Return standard laws for a binary operation constructor."""

    return {
        "idempotence": ("eq", operation(_X, _X), _X),
        "commutativity": ("eq", operation(_X, _Y), operation(_Y, _X)),
        "associativity": (
            "eq",
            operation(operation(_X, _Y), _Z),
            operation(_X, operation(_Y, _Z)),
        ),
        "left_distributivity": (
            "eq",
            operation(_X, operation(_Y, _Z)),
            operation(operation(_X, _Y), operation(_X, _Z)),
        ),
        "right_alternativity": (
            "eq",
            operation(operation(_X, _Y), _Y),
            operation(_X, operation(_Y, _Y)),
        ),
        "left_absorption": (
            "eq", operation(_X, operation(_X, _Y)), operation(_X, _Y)
        ),
        "right_absorption": (
            "eq", operation(operation(_X, _Y), _Y), operation(_X, _Y)
        ),
        "mediality": (
            "eq",
            operation(operation(_X, _Y), operation(_Z, _W)),
            operation(operation(_X, _Z), operation(_Y, _W)),
        ),
    }


def unary_laws(operation, binary_operation):
    """Return standard laws for a unary operation over a binary operation."""

    return {
        "idempotent_map": ("eq", operation(operation(_X)), operation(_X)),
        "involution": ("eq", operation(operation(_X)), _X),
        "endomorphism": (
            "eq",
            operation(binary_operation(_X, _Y)),
            binary_operation(operation(_X), operation(_Y)),
        ),
        "constant_map": ("eq", operation(_X), operation(_Y)),
    }


def _default_operation(left, right):
    return ("op", DEFAULT_SIGNATURE.operations[0].symbol, left, right)


BINARY_PROPERTIES = binary_laws(_default_operation)
