"""Run the complete certified selection screen over the axiom catalogue."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from equational.certification.certifier import CertificationSettings, Certifier
from equational.theories.catalogue import AxiomCatalogue
from equational.theories.records import Theory, theory_record
from equational.theories.selection.essential_models import check_essential_model
from equational.theories.selection.familiarity import check_nonassociative
from equational.theories.selection.independence import check_axiom_independence
from equational.theories.selection.mirrors import deduplicate_mirrors


@dataclass(frozen=True)
class SelectionSettings:
    solver_timeout_ms: int = 10_000
    vampire_timeout_seconds: int = 3

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in asdict(self).values()):
            raise ValueError("selection timeouts must be positive integers")


def select_catalogue(*, settings=SelectionSettings(), progress=None):
    catalogue = AxiomCatalogue()
    raw = tuple(Theory(f"pair-{index:04d}", tuple(axiom.formula for axiom in pair))
                for index, pair in enumerate(catalogue.pairs(), 1))
    deduplicated, mirrors = deduplicate_mirrors(raw)
    certification = CertificationSettings(
        max_carrier_size=5,
        solver_timeout_ms=settings.solver_timeout_ms,
        vampire_timeout_seconds=settings.vampire_timeout_seconds,
        proof_steps=24,
        proof_states=20_000,
        proof_extra_nodes=16,
        proof_seconds=.5,
    )
    checker = Certifier(certification)
    decisions, survivors = [], []
    counts = Counter(raw=len(raw), mirror_duplicates=len(mirrors))
    for index, theory in enumerate(deduplicated, 1):
        if progress:
            progress(f"Selecting {index}/{len(deduplicated)}: {theory.name}")
        independence = check_axiom_independence(theory, catalogue, checker)
        if independence["status"] != "independent":
            rejected_by = ["axiom_" + independence["status"]]
            nonassociative = essential = {"status": "skipped"}
        else:
            counts["independent"] += 1
            nonassociative = check_nonassociative(theory, catalogue, checker)
            if nonassociative["status"] != "nonassociative":
                rejected_by = [nonassociative["status"]]
                essential = {"status": "skipped"}
            else:
                counts["nonassociative"] += 1
                essential = check_essential_model(
                    theory, catalogue, solver_timeout_ms=settings.solver_timeout_ms)
                rejected_by = ([] if essential["status"] == "found" else
                               ["essential_model_" + essential["status"]])
        counts[rejected_by[0] if rejected_by else "accepted"] += 1
        record = {"theory": theory_record(theory), "independence": independence,
                  "associativity": nonassociative, "essential_model": essential,
                  "accepted": not rejected_by, "rejected_by": rejected_by}
        decisions.append(record)
        if not rejected_by:
            survivors.append(theory_record(theory))
    counts["deduplicated"] = len(deduplicated)
    counts["survivors"] = len(survivors)
    return {"format_version": 1, "artifact_type": "theory_selection",
            "settings": asdict(settings), "counts": dict(counts),
            "mirror_duplicates": mirrors, "survivors": survivors,
            "decisions": decisions}
