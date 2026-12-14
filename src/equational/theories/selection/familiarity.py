"""Filter only the explicitly excluded familiar associative case."""

from dataclasses import asdict

from equational.certification.evidence import EntailmentCheck
from equational.theories.properties import BINARY_PROPERTIES
from equational.theories.selection.small_models import countermodel


ASSOCIATIVITY = BINARY_PROPERTIES["associativity"]


def check_nonassociative(theory, catalogue, checker):
    """Require a checked countermodel to associativity; no other law is filtered."""
    table = countermodel(catalogue, theory.axioms, ASSOCIATIVITY)
    check = (EntailmentCheck(theory.axioms, ASSOCIATIVITY, "refuted",
                             "exact_size_2_3_model", countermodel=table)
             if table is not None else checker.check(theory.axioms, ASSOCIATIVITY))
    return {"status": {"proved": "associative", "refuted": "nonassociative"}.get(
        check.status, "unresolved"), "check": asdict(check)}
