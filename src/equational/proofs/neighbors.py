"""Proofs — neighbors."""

from __future__ import annotations


def _rewrite_neighbors(
    term: tuple,
    rules: tuple[tuple[tuple, tuple], ...],
) -> tuple[tuple, ...]:
    neighbors: set[tuple] = set()
    for pattern, replacement in rules:
        bindings = _match_term(pattern, term, {})
        if bindings is not None:
            neighbors.add(_instantiate_term(replacement, bindings))

    if term[0] == "op":
        arguments = term[2:]
        for index, argument in enumerate(arguments):
            for rewritten in _rewrite_neighbors(argument, rules):
                updated = list(arguments)
                updated[index] = rewritten
                neighbors.add((term[0], term[1], *updated))
    return tuple(neighbors)


def _match_term(
    pattern: tuple,
    value: tuple,
    bindings: dict[str, tuple],
) -> dict[str, tuple] | None:
    if pattern[0] == "var":
        name = pattern[1]
        if name in bindings:
            return bindings if bindings[name] == value else None
        return {**bindings, name: value}
    if (
        pattern[0] != "op"
        or value[0] != "op"
        or pattern[1] != value[1]
        or len(pattern) != len(value)
    ):
        return None
    current = bindings
    for pattern_argument, value_argument in zip(pattern[2:], value[2:]):
        matched = _match_term(pattern_argument, value_argument, current)
        if matched is None:
            return None
        current = matched
    return current


def _instantiate_term(term: tuple, bindings: dict[str, tuple]) -> tuple:
    if term[0] == "var":
        return bindings[term[1]]
    return (
        term[0],
        term[1],
        *(_instantiate_term(argument, bindings) for argument in term[2:]),
    )
