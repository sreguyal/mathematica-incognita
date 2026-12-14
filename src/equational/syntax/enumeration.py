"""Syntax — enumeration."""

from __future__ import annotations

from equational.syntax.signature import DEFAULT_SIGNATURE


def bounded_terms(
    variable_names: tuple[str, ...],
    max_nodes: int,
) -> tuple[tuple, ...]:
    """Enumerate the existing one-operation term language deterministically."""

    if (
        not variable_names
        or len(variable_names) != len(set(variable_names))
        or any(not isinstance(name, str) or not name for name in variable_names)
    ):
        raise ValueError("term variables must be nonempty and unique")
    if max_nodes < 1 or max_nodes % 2 == 0:
        raise ValueError("term bound must be positive and odd")
    if (
        len(DEFAULT_SIGNATURE.operations) != 1
        or DEFAULT_SIGNATURE.operations[0].arity != 2
    ):
        raise ValueError("term enumeration currently needs one binary operation")
    symbol = DEFAULT_SIGNATURE.operations[0].symbol
    by_nodes: dict[int, tuple[tuple, ...]] = {
        1: tuple(("var", name) for name in variable_names)
    }
    for node_count in range(3, max_nodes + 1, 2):
        terms = set()
        for left_nodes in range(1, node_count - 1, 2):
            right_nodes = node_count - 1 - left_nodes
            for left in by_nodes[left_nodes]:
                for right in by_nodes[right_nodes]:
                    terms.add(("op", symbol, left, right))
        by_nodes[node_count] = tuple(sorted(terms, key=repr))
    return tuple(
        term
        for node_count in sorted(by_nodes)
        for term in by_nodes[node_count]
    )
