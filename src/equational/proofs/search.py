"""Proofs — search."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from equational.proofs.neighbors import _rewrite_neighbors
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.proofs.rewriting import (
    match_identity,
    replace_subterm,
    replay_equational_derivation,
    subterm,
)
from equational.syntax.axioms import AxiomSpec
from equational.syntax.formulas import collect_vars, term_node_count


def complete_rewrite_node_bound(axioms, target, steps):
    """Bound every intermediate term in a proof of at most ``steps`` rewrites."""
    if not axioms or any(axiom[0] != "eq" for axiom in axioms):
        raise ValueError("rewrite growth bounds require equational axioms")
    if target[0] != "eq":
        raise ValueError("rewrite growth bounds require an equational target")
    if steps < 0:
        raise ValueError("rewrite step bound must be nonnegative")

    def counts(term):
        if term[0] == "var":
            return Counter({term[1]: 1}), 0
        if term[0] != "op":
            raise ValueError(f"unsupported rewrite term {term!r}")
        children = [counts(child) for child in term[2:]]
        return (sum((variables for variables, _ in children), Counter()),
                1 + sum(nodes for _, nodes in children))

    growth = []
    for axiom in axioms:
        if collect_vars(axiom[1]) != collect_vars(axiom[2]):
            raise ValueError("complete rewrite bounds require regular identities")
        for left, right in ((axiom[1], axiom[2]), (axiom[2], axiom[1])):
            left_counts, left_nodes = counts(left)
            right_counts, right_nodes = counts(right)
            factor = max(((right_counts[name] + left_counts[name] - 1)
                          // left_counts[name] for name in left_counts), default=1)
            growth.append((factor, max(0, right_nodes - factor * left_nodes)))
    limits = []
    for term, depth in zip(target[1:], (steps // 2, steps - steps // 2)):
        nodes = term_node_count(term)
        for _ in range(depth):
            nodes = max(factor * nodes + extra for factor, extra in growth)
        limits.append(nodes)
    return max(limits)


def witness_derivation(nodes: tuple[tuple, ...], axioms: tuple[AxiomSpec, ...]) -> EquationalDerivation:
    """Recover each contextual rule application and independently replay it."""
    def positions(term, path=()):
        yield path
        if term[0] == "op":
            for index, child in enumerate(term[2:]):
                yield from positions(child, (*path, index))

    steps = []
    for before, after in zip(nodes, nodes[1:]):
        found = None
        for path in positions(before):
            try:
                fragment = ("eq", subterm(before, path), subterm(after, path))
            except (IndexError, ValueError):
                continue
            if replace_subterm(before, path, fragment[2]) != after:
                continue
            for axiom in axioms:
                for reverse in (False, True):
                    pattern = ("eq", axiom.formula[2], axiom.formula[1]) if reverse else axiom.formula
                    try:
                        substitution = match_identity(pattern, fragment)
                    except ValueError:
                        continue
                    found = RewriteStep(axiom.id, substitution, path, reverse)
                    break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            raise ValueError("rewrite witness has an unreplayable edge")
        steps.append(found)
    proof = EquationalDerivation(nodes, tuple(steps))
    replay_equational_derivation(("eq", nodes[0], nodes[-1]), proof,
                                 {axiom.id: axiom.formula for axiom in axioms})
    return proof


def find_witness(axioms, target, budget, *, max_steps, max_term_nodes=None):
    """Early-meeting BFS gives an upper bound, never a shortest-path claim."""
    nodes = (max_term_nodes if max_term_nodes is not None else
             max(map(term_node_count, target[1:])) + budget.witness_extra_nodes)
    deadline = perf_counter() + budget.witness_timeout_seconds
    parents = [{target[1]: None}, {target[2]: None}]
    frontiers = [[target[1]], [target[2]]]
    depths = [0, 0]
    rules = tuple(oriented for axiom in axioms for oriented in
                  ((axiom[1], axiom[2]), (axiom[2], axiom[1])))
    status = "exhausted_within_bounds"
    while frontiers[0] and frontiers[1] and sum(depths) < max_steps:
        side = 0 if len(frontiers[0]) <= len(frontiers[1]) else 1
        other = 1 - side
        following = []
        for term in frontiers[side]:
            for neighbor in _rewrite_neighbors(term, rules):
                if perf_counter() >= deadline:
                    return None, "time_limit", nodes, sum(map(len, parents))
                if term_node_count(neighbor) > nodes or neighbor in parents[side]:
                    continue
                if len(parents[side]) >= budget.max_states_per_direction:
                    return None, "state_limit", nodes, sum(map(len, parents))
                parents[side][neighbor] = term
                if neighbor in parents[other]:
                    paths = []
                    for mapping in parents:
                        path, current = [], neighbor
                        while current is not None:
                            path.append(current)
                            current = mapping[current]
                        paths.append(path)
                    return tuple(reversed(paths[0])) + tuple(paths[1][1:]), "found", nodes, sum(map(len, parents))
                following.append(neighbor)
        frontiers[side] = following
        depths[side] += 1
    return None, status, nodes, sum(map(len, parents))


def positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def positive_seconds(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class RewriteSearchBudget:
    """Resource limits for the bounded rewrite witness search."""

    max_states_per_direction: int = 50_000
    witness_extra_nodes: int = 12
    witness_timeout_seconds: float = 1.0

    def __post_init__(self) -> None:
        positive_integer(self.max_states_per_direction, "max_states_per_direction")
        if not isinstance(self.witness_extra_nodes, int) or isinstance(self.witness_extra_nodes, bool) or self.witness_extra_nodes < 0:
            raise ValueError("witness_extra_nodes must be a nonnegative integer")
        positive_seconds(self.witness_timeout_seconds, "witness_timeout_seconds")
