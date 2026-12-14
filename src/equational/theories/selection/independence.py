"""Certified two-axiom irredundancy filter."""

from dataclasses import asdict

from equational.certification.evidence import EntailmentCheck
from equational.theories.selection.small_models import countermodel


def check_axiom_independence(theory, catalogue, checker):
    """Require a checked countermodel in both singleton-axiom directions."""
    checks = []
    for premise, conclusion in ((theory.axioms[0], theory.axioms[1]),
                                (theory.axioms[1], theory.axioms[0])):
        table = countermodel(catalogue, (premise,), conclusion)
        check = (EntailmentCheck((premise,), conclusion.formula, "refuted",
                                 "exact_size_2_3_model", countermodel=table)
                 if table is not None else checker.check((premise,), conclusion.formula))
        checks.append(check)
    status = ("independent" if all(check.status == "refuted" for check in checks)
              else "redundant" if any(check.status == "proved" for check in checks)
              else "unresolved")
    return {"status": status, "checks": [asdict(check) for check in checks]}
