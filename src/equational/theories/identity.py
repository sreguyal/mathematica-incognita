"""Theories — identity."""

from __future__ import annotations

import json
from hashlib import sha256

from equational.syntax.formulas import identity_equivalence_key
from equational.syntax.signature import DEFAULT_SIGNATURE


def _content_id(kind: str, value: tuple) -> str:
    payload = json.dumps((DEFAULT_SIGNATURE.id, value), ensure_ascii=False, separators=(",", ":"))
    return kind + "." + sha256(payload.encode("utf-8")).hexdigest()


def structure_id(axioms: tuple[tuple, ...]) -> str:
    """Identify an axiom presentation independently of targets and local names."""
    return _content_id("structure", tuple(sorted(identity_equivalence_key(a) for a in axioms)))
