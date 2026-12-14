"""Theories — records."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from equational.syntax.axioms import axioms
from equational.syntax.formulas import formula_repr, identity_equivalence_key
from equational.syntax.identities import validate_identity
from equational.theories.identity import structure_id


@dataclass(frozen=True)
class Theory:
    name: str
    formulas: tuple[tuple, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or not self.formulas:
            raise ValueError("a theory needs a name and axioms")
        for formula in self.formulas:
            validate_identity(formula)
        object.__setattr__(self, "formulas", tuple(sorted({identity_equivalence_key(f) for f in self.formulas})))

    @property
    def id(self):
        return structure_id(self.formulas)

    @property
    def axioms(self):
        return axioms(self.formulas)

    @property
    def text(self):
        return ("A nonempty carrier with one total binary operation *. All variables are universally quantified.\n\n"
                + "\n".join(f"{a.id}: {formula_repr(a.formula).replace('⋆', '*')}" for a in self.axioms))


def theory_record(theory):
    return {**asdict(theory), "id": theory.id}
