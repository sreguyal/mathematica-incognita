"""Nondegeneracy filter using carrier sizes two through five."""

from equational.semantics.enumeration import find_essential_binary_model
from equational.semantics.solver_outcomes import SolverUnknown
from equational.theories.selection.small_models import essential_witness


def check_essential_model(theory, catalogue, *, solver_timeout_ms):
    """Require one checked model where changing either input can change output."""
    table = essential_witness(catalogue, theory.axioms)
    if table is not None:
        return {"status": "found", "carrier_size": len(table), "table": table,
                "unknown_sizes": []}
    unknown = []
    for size in (4, 5):
        try:
            table = find_essential_binary_model(
                theory.axioms, carrier_size=size, solver_timeout_ms=solver_timeout_ms)
        except SolverUnknown as exc:
            unknown.append({"carrier_size": size, "error": str(exc)})
            continue
        if table is not None:
            return {"status": "found", "carrier_size": size, "table": table,
                    "unknown_sizes": unknown}
    return {"status": "unresolved" if unknown else "absent_through_5",
            "carrier_size": None, "table": None, "unknown_sizes": unknown}
