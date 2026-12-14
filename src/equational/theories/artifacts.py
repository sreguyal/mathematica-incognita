"""Theories — artifacts."""

from __future__ import annotations

import json
import yaml
from pathlib import Path

from equational.persistence import freeze
from equational.syntax.identities import parse_identity
from equational.theories.records import Theory


def load_theories(path):
    """Import only axioms: native YAML/JSON or an existing structure index/bank."""
    path = Path(path)
    if path.is_dir():
        matches = [path / name for name in ("theories.json", "structures.json", "bank.json") if (path / name).is_file()]
        if len(matches) != 1:
            raise ValueError("select a theory input file explicitly when a directory has zero or multiple candidates")
        path = matches[0]
    text = path.read_text(encoding="utf-8")
    record = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(record, dict):
        raise ValueError("theory input must be a mapping")
    rows = record.get("theories", record.get("structures", record.get("exams")))
    if not isinstance(rows, list) or not rows:
        raise ValueError("theory input needs a nonempty theories list")
    theories = []
    for i, row in enumerate(rows, 1):
        row = row.get("theory", row)
        formulas = row.get("formulas", row.get("axioms"))
        if not isinstance(formulas, list):
            raise ValueError("theory axioms must be a list")
        formulas = tuple(parse_identity(f) if isinstance(f, str) else freeze(f.get("formula") if isinstance(f, dict) else f)
                         for f in formulas)
        theory = Theory(row.get("name", f"theory-{i:03d}"), formulas)
        if "id" in row and str(row["id"]).startswith("structure.") and row["id"] != theory.id:
            raise ValueError("source theory ID disagrees with its axioms")
        theories.append(theory)
    if len({t.id for t in theories}) != len(theories) or len({t.name for t in theories}) != len(theories):
        raise ValueError("theory inputs must have distinct presentations and names")
    return tuple(theories)
