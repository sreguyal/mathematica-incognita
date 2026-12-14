"""Proofs — rewriting."""

from __future__ import annotations

from typing import Mapping

from equational.proofs.records import EquationalDerivation
from equational.syntax.formulas import canonical_variable_name, collect_vars


def instantiate_term(term: tuple, substitution: Mapping[str, tuple]) -> tuple:
    if term[0] == "var":
        try:
            return substitution[term[1]]
        except KeyError as exc:
            raise ValueError(
                f"proof substitution is missing variable {term[1]!r}"
            ) from exc
    if term[0] == "op":
        return (
            term[0],
            term[1],
            *(instantiate_term(argument, substitution) for argument in term[2:]),
        )
    raise ValueError(f"unsupported proof term {term!r}")


def identity_substitution(formula: tuple) -> tuple[tuple[str, tuple], ...]:
    """Return the identity variable mapping for an equational formula."""

    if formula[0] != "eq":
        raise ValueError("identity substitution requires an equation")
    return tuple(
        (name, ("var", name)) for name in sorted(collect_vars(formula))
    )


def instantiate_identity(
    formula: tuple,
    substitution: tuple[tuple[str, tuple], ...],
) -> tuple:
    """Instantiate every variable of one identity."""

    if formula[0] != "eq":
        raise ValueError("identity instantiation requires an equation")
    mapping = dict(substitution)
    if set(mapping) != collect_vars(formula):
        raise ValueError("identity substitution must cover exactly its variables")
    return (
        "eq",
        instantiate_term(formula[1], mapping),
        instantiate_term(formula[2], mapping),
    )


def match_identity(
    pattern: tuple,
    instance: tuple,
) -> tuple[tuple[str, tuple], ...]:
    """Match one general identity against a concrete identity instance."""

    if pattern[0] != instance[0] or pattern[0] != "eq":
        raise ValueError("identity matching requires two equations")
    bindings: dict[str, tuple] = {}

    def match_term(pattern_term: tuple, value: tuple) -> None:
        if pattern_term[0] == "var":
            name = pattern_term[1]
            previous = bindings.setdefault(name, value)
            if previous != value:
                raise ValueError("identity instance has inconsistent bindings")
            return
        if (
            pattern_term[0] != "op"
            or value[0] != "op"
            or pattern_term[1] != value[1]
            or len(pattern_term) != len(value)
        ):
            raise ValueError("identity instance does not match the pattern")
        for pattern_argument, value_argument in zip(
            pattern_term[2:],
            value[2:],
        ):
            match_term(pattern_argument, value_argument)

    match_term(pattern[1], instance[1])
    match_term(pattern[2], instance[2])
    if set(bindings) != collect_vars(pattern):
        raise ValueError("identity match did not bind every pattern variable")
    substitution = tuple((name, bindings[name]) for name in sorted(bindings))
    if instantiate_identity(pattern, substitution) != instance:
        raise ValueError("identity match failed replay")
    return substitution


def subterm(term: tuple, path: tuple[int, ...]) -> tuple:
    current = term
    for index in path:
        arguments = current[2:] if current and current[0] == "op" else ()
        if index >= len(arguments):
            raise ValueError(f"proof rewrite path {path!r} leaves the term")
        current = arguments[index]
    return current


def replace_subterm(
    term: tuple,
    path: tuple[int, ...],
    replacement: tuple,
) -> tuple:
    if not path:
        return replacement
    if not term or term[0] != "op":
        raise ValueError(f"proof rewrite path {path!r} leaves the term")
    index, *rest = path
    arguments = list(term[2:])
    if index >= len(arguments):
        raise ValueError(f"proof rewrite path {path!r} leaves the term")
    arguments[index] = replace_subterm(
        arguments[index],
        tuple(rest),
        replacement,
    )
    return (term[0], term[1], *arguments)


def replay_equational_derivation(
    conclusion: tuple,
    derivation: EquationalDerivation,
    rules: Mapping[str, tuple],
) -> tuple[tuple, ...]:
    """Replay a derivation against an explicit map of available identities."""

    if conclusion[0] != "eq":
        raise ValueError("equational derivations support only identity conclusions")
    if (
        derivation.nodes[0] != conclusion[1]
        or derivation.nodes[-1] != conclusion[2]
    ):
        raise ValueError("derivation endpoints do not match its conclusion")

    for source, destination, step in zip(
        derivation.nodes,
        derivation.nodes[1:],
        derivation.steps,
    ):
        try:
            rule = rules[step.rule_id]
        except KeyError as exc:
            raise ValueError(
                f"derivation references unavailable rule {step.rule_id!r}"
            ) from exc
        if rule[0] != "eq":
            raise ValueError("equational derivations can use only identity rules")
        substitution = dict(step.substitution)
        if set(substitution) != collect_vars(rule):
            raise ValueError(
                "rewrite substitution must cover exactly the rule variables"
            )
        instantiated_left = instantiate_term(rule[1], substitution)
        instantiated_right = instantiate_term(rule[2], substitution)
        if step.reverse:
            instantiated_left, instantiated_right = (
                instantiated_right,
                instantiated_left,
            )
        if subterm(source, step.path) != instantiated_left:
            raise ValueError("rewrite source is not an instance of its rule")
        if replace_subterm(source, step.path, instantiated_right) != destination:
            raise ValueError("rewrite destination is not an instance of its rule")
    return derivation.nodes


def identities_alpha_equivalent(first: tuple, second: tuple) -> bool:
    """Return whether two oriented identities differ only by variable names."""

    if first[0] != "eq" or second[0] != "eq":
        raise ValueError("alpha-equivalence checking requires identities")

    def normalize(formula: tuple) -> tuple:
        names: dict[str, str] = {}

        def normalize_term(term: tuple) -> tuple:
            if term[0] == "var":
                name = names.setdefault(term[1], canonical_variable_name(len(names)))
                return ("var", name)
            if term[0] == "op":
                return (
                    term[0],
                    term[1],
                    *(normalize_term(argument) for argument in term[2:]),
                )
            raise ValueError(f"unsupported identity term {term!r}")

        return (
            "eq",
            normalize_term(formula[1]),
            normalize_term(formula[2]),
        )

    return normalize(first) == normalize(second)


def anti_unify(
    first: tuple,
    second: tuple,
    variable_names: tuple[str, ...] = ("u", "v", "w"),
) -> tuple[tuple, tuple[tuple[str, tuple], ...], tuple[tuple[str, tuple], ...]]:
    """Return a bounded least-general generalization and both substitutions."""

    if len(variable_names) != len(set(variable_names)):
        raise ValueError("anti-unification variable names must be unique")
    used_names = collect_vars(first) | collect_vars(second)
    fresh_names: list[str] = []
    for preferred_name in variable_names:
        name = preferred_name
        suffix = 1
        while name in used_names:
            name = f"{preferred_name}_{suffix}"
            suffix += 1
        fresh_names.append(name)
        used_names.add(name)
    names = iter(fresh_names)
    memo: dict[tuple[tuple, tuple], tuple] = {}
    first_substitution: dict[str, tuple] = {}
    second_substitution: dict[str, tuple] = {}

    def visit(left: tuple, right: tuple) -> tuple:
        if left == right:
            return left
        same_operator = (
            left[0] == right[0] == "op"
            and left[1] == right[1]
            and len(left) == len(right)
        )
        if same_operator:
            return (
                left[0],
                left[1],
                *(visit(a, b) for a, b in zip(left[2:], right[2:])),
            )
        if left[0] == right[0] == "eq":
            return ("eq", visit(left[1], right[1]), visit(left[2], right[2]))
        key = (left, right)
        if key not in memo:
            try:
                name = next(names)
            except StopIteration as exc:
                raise ValueError(
                    "anti-unification exceeded its variable budget"
                ) from exc
            memo[key] = ("var", name)
            first_substitution[name] = left
            second_substitution[name] = right
        return memo[key]

    generalization = visit(first, second)
    for name in sorted(collect_vars(generalization)):
        first_substitution.setdefault(name, ("var", name))
        second_substitution.setdefault(name, ("var", name))
    substitutions = (
        tuple(first_substitution.items()),
        tuple(second_substitution.items()),
    )

    def instantiate(
        node: tuple,
        substitution: tuple[tuple[str, tuple], ...],
    ) -> tuple:
        mapping = dict(substitution)
        if node[0] == "eq":
            return (
                "eq",
                instantiate_term(node[1], mapping),
                instantiate_term(node[2], mapping),
            )
        return instantiate_term(node, mapping)

    if (
        instantiate(generalization, substitutions[0]) != first
        or instantiate(generalization, substitutions[1]) != second
    ):
        raise ValueError("anti-unification failed to reconstruct its inputs")
    return generalization, *substitutions
