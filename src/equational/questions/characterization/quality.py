"""Characterize candidate shortcuts and axiom instances."""

from __future__ import annotations

from equational.proofs.rewriting import match_identity
from equational.semantics.countermodels import find_countermodel
from equational.semantics.profiles import enumerate_satisfying_binary_tables
from equational.semantics.tables import model_from_table


def axiom_instance(premises, conclusion):
    """Detect one axiom substitution, also reversed or in an unchanged context."""
    def matches(left, right):
        for axiom in premises:
            for reverse in (False, True):
                a, b = axiom.formula[1:]
                try:
                    match_identity(("eq", b, a) if reverse else axiom.formula, ("eq", left, right))
                except ValueError:
                    continue
                return axiom.id
        if left[0] == right[0] == "op" and left[1:2] == right[1:2] and len(left) == len(right):
            differences = [(a, b) for a, b in zip(left[2:], right[2:]) if a != b]
            if len(differences) == 1:
                return matches(*differences[0])
        return None

    return matches(*conclusion[1:])


def elementary_countermodel(premises, conclusion, *, min_countermodel_size=3,
                           solver_timeout_ms=2000):
    """Find the smallest countermodel below the configured admission threshold.

    Sizes two and three exhaust all tables modulo carrier relabeling. Larger
    sizes use an exact finite encoding: absence requires UNSAT, and unknown
    results propagate. A singleton cannot refute an identity.
    """
    if type(min_countermodel_size) is not int or not 2 <= min_countermodel_size <= 5:
        raise ValueError("minimum countermodel size must be an integer in 2..5")
    for size in range(2, min_countermodel_size):
        if size <= 3:
            tables = enumerate_satisfying_binary_tables(
                premises, carrier_size=size, require_both_arguments_essential=False)
            table = next((t for t in tables
                          if not model_from_table(t).satisfies(conclusion)), None)
        else:
            table = find_countermodel(
                premises=tuple(a.formula for a in premises), conclusion=conclusion,
                carrier_size=size, solver_timeout_ms=solver_timeout_ms)
        if table is not None:
            return {"carrier_size": size, "table": table}
    return None
