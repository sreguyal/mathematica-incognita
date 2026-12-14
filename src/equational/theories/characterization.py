"""Theories — characterization."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict
from itertools import combinations

from equational.certification.certifier import Certifier
from equational.proofs.neighbors import _match_term
from equational.proofs.rewriting import instantiate_term
from equational.semantics.enumeration import characterize_binary_model_tables
from equational.syntax.enumeration import bounded_terms
from equational.syntax.formulas import collect_vars, identity_equivalence_key, term_depth, term_node_count
from equational.theories.identity import structure_id
from equational.theories.properties import BINARY_PROPERTIES
from equational.theories.relationships import StructureGroup, analyze_family_structure


def _members(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def _bounded_rewrite_graph(formulas, terms):
    """Complete contextual rewrite graph, including laws with erased variables.

    Terms arrive in increasing size, so child neighborhoods are already built.
    Integer bit sets keep even a collapsing law such as x=y compact.
    """
    indices = {term: i for i, term in enumerate(terms)}
    rules = tuple((left, right, collect_vars(right)) for f in formulas
                  for left, right in ((f[1], f[2]), (f[2], f[1])))
    graph = []
    for i, term in enumerate(terms):
        neighbors = 0
        for pattern, replacement, variables in rules:
            bindings = _match_term(pattern, term, {})
            if bindings is None:
                continue
            if variables <= bindings.keys():
                target = indices.get(instantiate_term(replacement, bindings))
                if target is not None:
                    neighbors |= 1 << target
            else:
                # Match the replacement too, binding any variables absent from
                # the source. Enumerating destinations avoids unbounded substitutions.
                for j, destination in enumerate(terms):
                    if _match_term(replacement, destination, bindings) is not None:
                        neighbors |= 1 << j
        if term[0] == "op":
            for position, child in enumerate(term[2:], 2):
                for j in _members(graph[indices[child]]):
                    arguments = list(term)
                    arguments[position] = terms[j]
                    target = indices.get(tuple(arguments))
                    if target is not None:
                        neighbors |= 1 << target
        graph.append(neighbors & ~(1 << i))
    return graph


def _bounded_axiom_instances(formulas, terms, endpoints):
    """Canonical endpoint equations that are direct root axiom instances."""
    indices = {term: i for i, term in enumerate(terms)}
    rules = tuple((left, right, collect_vars(right)) for formula in formulas
                  for left, right in ((formula[1], formula[2]),
                                      (formula[2], formula[1])))
    instances = set()
    for source in endpoints:
        term = terms[source]
        for pattern, replacement, replacement_variables in rules:
            bindings = _match_term(pattern, term, {})
            if bindings is None:
                continue
            if replacement_variables <= bindings.keys():
                target = indices.get(instantiate_term(replacement, bindings))
                destinations = () if target is None else (target,)
            else:
                destinations = (target for target in endpoints
                                if _match_term(replacement, terms[target], bindings)
                                is not None)
            for target in destinations:
                if target in endpoints and target != source:
                    instances.add(identity_equivalence_key(
                        ("eq", term, terms[target])))
    return instances


def characterize_consequences(theory, *, max_conclusion_nodes=7, max_conclusion_depth=3,
                             max_intermediate_nodes=11, variable_names=("x", "y", "z"),
                             distances=(5, 10, 20)):
    """Count equations by shortest distance in a complete size-bounded graph.

    Conclusion bounds apply to each side. Counts exclude reflexivity, include
    axiom instances, and identify equations under renaming and reversal.
    The collapse statistic uses labelled endpoint terms, before that deduplication.
    Components allow arbitrarily many steps within the intermediate-size bound;
    they are not claims about unrestricted equivalence classes.
    """
    if (type(max_conclusion_nodes) is not int or max_conclusion_nodes < 1
            or max_conclusion_nodes % 2 == 0
            or type(max_intermediate_nodes) is not int
            or max_intermediate_nodes < max_conclusion_nodes or max_intermediate_nodes % 2 == 0
            or type(max_conclusion_depth) is not int or max_conclusion_depth < 0):
        raise ValueError("positive odd node bounds must contain conclusions; depth must be nonnegative")
    if (not distances or any(type(d) is not int or d < 1 for d in distances)
            or tuple(sorted(set(distances))) != tuple(distances)):
        raise ValueError("distances must be strictly increasing positive integers")
    terms = bounded_terms(tuple(variable_names), max_intermediate_nodes)
    endpoints = {i for i, t in enumerate(terms) if term_node_count(t) <= max_conclusion_nodes
                 and term_depth(t) <= max_conclusion_depth}
    graph = _bounded_rewrite_graph(theory.formulas, terms)
    all_bits = (1 << len(terms)) - 1

    # Component sizes are measured only on eligible conclusion terms.
    unseen, component_sizes = all_bits, []
    while unseen:
        frontier = unseen & -unseen
        unseen ^= frontier
        size = 0
        while frontier:
            following = 0
            for i in _members(frontier):
                size += i in endpoints
                following |= graph[i]
            frontier = following & unseen
            unseen ^= frontier
        if size:
            component_sizes.append(size)

    minimum_distances = {}
    for source in sorted(endpoints):
        unseen = all_bits ^ (1 << source)
        queue = deque(((source, 0),))
        while queue:
            current, depth = queue.popleft()
            if depth == distances[-1]:
                continue
            following = graph[current] & unseen
            unseen ^= following
            for target in _members(following):
                queue.append((target, depth + 1))
                if target in endpoints and source < target:
                    key = identity_equivalence_key(("eq", terms[source], terms[target]))
                    minimum_distances[key] = min(minimum_distances.get(key, depth + 1), depth + 1)
    histogram = Counter(minimum_distances.values())
    axiom_instances = (_bounded_axiom_instances(theory.formulas, terms, endpoints)
                       & minimum_distances.keys())
    nontrivial = {key: distance for key, distance in minimum_distances.items()
                  if key not in axiom_instances}
    nontrivial_histogram = Counter(nontrivial.values())
    largest = max(component_sizes)
    endpoint_pairs = len(endpoints) * (len(endpoints) - 1) // 2
    collapsed_pairs = sum(size * (size - 1) // 2 for size in component_sizes)
    return {
        "bounds": {"max_conclusion_nodes": max_conclusion_nodes,
                   "max_conclusion_depth": max_conclusion_depth,
                   "max_intermediate_nodes": max_intermediate_nodes,
                   "variable_names": list(variable_names), "distances": list(distances)},
        "counting": "nonreflexive equations up to variable renaming and side reversal; includes axiom instances",
        "complete_within_bounds": True,
        "intermediate_term_count": len(terms), "conclusion_term_count": len(endpoints),
        "counts_by_distance": {str(d): histogram[d] for d in range(1, distances[-1] + 1)},
        "counts_within_distance": {str(d): sum(n for step, n in histogram.items() if step <= d)
                                   for d in distances},
        "bounded_equivalence_class_count": len(component_sizes),
        "largest_class_term_count": largest,
        "largest_class_fraction": largest / len(endpoints),
        "pairwise_collapse_density": (collapsed_pairs / endpoint_pairs
                                      if endpoint_pairs else 0.0),
        "axiom_instance_count": len(axiom_instances),
        "nontrivial_consequence_count": len(nontrivial),
        "nontrivial_consequence_fraction": (
            len(nontrivial) / len(minimum_distances) if minimum_distances else 0.0),
        "nontrivial_counts_by_distance": {
            str(d): nontrivial_histogram[d] for d in range(1, distances[-1] + 1)},
    }


def mirror_id(theory):
    def reverse(term):
        return term if term[0] == "var" else ("op", "⋆", reverse(term[3]), reverse(term[2]))
    return structure_id(tuple(("eq", reverse(f[1]), reverse(f[2])) for f in theory.formulas))


def characterize_corpus(theories, *, checker=None, progress=None):
    checker = checker or Certifier()
    profiles = []
    for theory in theories:
        if progress:
            progress(f"Characterizing {theory.name}")
        pools = characterize_binary_model_tables(theory.axioms, carrier_sizes=(2, 3))
        checker.context.add_models(pools)
        profiles.append({"theory_id": theory.id, "models": [asdict(p) for p in pools],
                         "consequences": characterize_consequences(theory),
                         "properties": {name: asdict(checker.check(theory.axioms, formula))
                                        for name, formula in BINARY_PROPERTIES.items()}})
    if progress:
        progress("Checking equivalence and implication relationships")
    family = analyze_family_structure(tuple(StructureGroup(t.id, t.formulas) for t in theories),
                                      settings=checker.solver_settings, context=checker.context,
                                      checker=checker._search)
    mirrors = [(a.id, b.id) for a, b in combinations(theories, 2) if mirror_id(a) == b.id]
    return {"profiles": profiles, "family": asdict(family), "syntactic_mirrors": mirrors}
