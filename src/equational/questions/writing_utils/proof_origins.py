"""Identify exact rewrite proofs for candidate provenance."""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256

from equational.certification.evidence import EntailmentCheck


def proof_id(evidence: EntailmentCheck) -> str:
    """Identify an exact path and presentation, not just its endpoint theorem."""
    if evidence.status != "proved" or evidence.proof is None:
        raise ValueError("a proof parent requires an explicit proved rewrite chain")
    payload = (tuple((a.id, a.formula) for a in evidence.premises), asdict(evidence.proof))
    return "proof." + sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
