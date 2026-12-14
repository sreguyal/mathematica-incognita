"""Fast exact size-two/three model screens for catalogue identities."""

from functools import lru_cache

from equational.semantics.tables import binary_arguments_are_essential
from equational.theories.catalogue import model_mask, operation_tables


def _nested(table, size):
    return tuple(tuple(table[size * row:size * (row + 1)]) for row in range(size))


@lru_cache(maxsize=2)
def essential_mask(size):
    bits = 0
    for index, table in enumerate(operation_tables(size)):
        if binary_arguments_are_essential(_nested(table, size)):
            bits |= 1 << index
    return bits


def first_table(mask, size):
    if not mask:
        return None
    index = (mask & -mask).bit_length() - 1
    return _nested(operation_tables(size)[index], size)


def countermodel(catalogue, premises, conclusion):
    """Find a labelled size-two/three model of premises violating conclusion."""
    mask = lambda value, size: (catalogue.mask(value, size)
                                if hasattr(value, "formula") else model_mask(value, size))
    for size in (2, 3):
        common = (1 << len(operation_tables(size))) - 1
        for premise in premises:
            common &= mask(premise, size)
        witness = first_table(common & ~mask(conclusion, size), size)
        if witness is not None:
            return witness
    return None


def essential_witness(catalogue, axioms):
    """Find a size-two/three model of the axioms using both arguments."""
    for size, common in zip((2, 3), catalogue.common_masks(axioms)):
        witness = first_table(common & essential_mask(size), size)
        if witness is not None:
            return witness
    return None
