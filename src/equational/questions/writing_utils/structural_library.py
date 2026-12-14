"""Common terms, laws, definitions, and candidate-shape filtering."""

from __future__ import annotations

from itertools import combinations
from random import Random

from equational.syntax.enumeration import bounded_terms
from equational.syntax.formulas import collect_vars, identity_equivalence_key, term_node_count


X, Y, Z = (("var", name) for name in "xyz")


def op(a, b):
    return ("op", "⋆", a, b)


def short_identities(limit, seed):
    terms = bounded_terms(("x", "y"), 5)
    identities = sorted({identity_equivalence_key(("eq", left, right))
                         for left, right in combinations(terms, 2)})
    Random(seed).shuffle(identities)
    return tuple(identities[:limit])


def binary_derived_constructions():
    return {
        "square_product": op(op(X, X), op(Y, Y)),
        "repeat_right": op(op(X, Y), Y),
        "repeat_left": op(X, op(X, Y)),
        "opposite_product": op(op(X, Y), op(Y, X)),
    }


def unary_derived_constructions():
    return {
        "square": op(X, X),
        "left_cube": op(op(X, X), X),
        "right_cube": op(X, op(X, X)),
        "square_of_square": op(op(X, X), op(X, X)),
    }


def deduplicate(candidates):
    unique = {}
    for candidate in candidates:
        if (candidate.expanded[1] != candidate.expanded[2]
                and len(collect_vars(candidate.expanded)) <= 4
                and max(term_node_count(term) for term in candidate.expanded[1:]) <= 63):
            unique.setdefault(candidate.key, candidate)
    return tuple(unique.values())
