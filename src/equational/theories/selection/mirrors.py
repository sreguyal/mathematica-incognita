"""Presentation and opposite-operation deduplication."""

from equational.theories.characterization import mirror_id


def deduplicate_mirrors(theories):
    """Keep the first deterministic representative of each mirror pair."""
    kept, duplicates, representatives = [], {}, {}
    for theory in theories:
        key = min(theory.id, mirror_id(theory))
        if key in representatives:
            duplicates[theory.id] = representatives[key]
        else:
            representatives[key] = theory.id
            kept.append(theory)
    return tuple(kept), duplicates
