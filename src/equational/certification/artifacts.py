"""Certification — artifacts."""

from __future__ import annotations

from equational.certification.evidence import EntailmentCheck
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.syntax.axioms import AxiomKind, AxiomSpec


def _freeze(value):
    return tuple(_freeze(item) for item in value) if isinstance(value, list) else value


def axiom_from_record(value: dict) -> AxiomSpec:
    return AxiomSpec(**{**value, "kind": AxiomKind(value["kind"]), "formula": _freeze(value["formula"])})


def entailment_from_record(value: dict) -> EntailmentCheck:
    """Decode and validate shared proof/countermodel evidence without searches."""
    def proof(value):
        if value is None:
            return None
        return EquationalDerivation(
            nodes=_freeze(value["nodes"]),
            steps=tuple(RewriteStep(**{
                **step, "path": _freeze(step["path"]),
                "substitution": _freeze(step["substitution"]),
            }) for step in value["steps"]),
        )

    return EntailmentCheck(**{
        **value, "premises": tuple(axiom_from_record(a) for a in value["premises"]),
        "conclusion": _freeze(value["conclusion"]),
        "countermodel": _freeze(value["countermodel"]), "proof": proof(value["proof"]),
        "support": tuple(entailment_from_record(c) for c in value.get("support", ())),
    })
