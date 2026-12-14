"""Definitions, candidates, and individually certified questions."""

from __future__ import annotations

from dataclasses import dataclass, field

from equational.certification.evidence import EntailmentCheck
from equational.persistence import digest, freeze
from equational.proofs.rewriting import instantiate_term
from equational.syntax.axioms import axioms
from equational.syntax.formulas import collect_vars, identity_equivalence_key
from equational.syntax.identities import validate_identity


SUBJECTS = ("basic", "derived_structure", "assumptions",
            "axiom_ablation", "equational")

DERIVED_STRUCTURE_TAGS = ("operation_laws", "preservation", "image_laws")


TRACKS = ("deduction", "refutation")


ALL_FAMILIES = SUBJECTS


@dataclass(frozen=True)
class Definition:
    symbol: str
    parameters: tuple[str, ...]
    body: tuple

    def __post_init__(self):
        validate_identity(("eq", self.body, self.body))
        if (self.symbol not in ("p", "u") or len(self.parameters) not in (1, 2)
                or len(set(self.parameters)) != len(self.parameters)
                or not collect_vars(self.body) <= set(self.parameters)):
            raise ValueError("invalid derived operation definition")


@dataclass(frozen=True)
class Candidate:
    family: str
    topic: str
    template: str
    claim: tuple
    definitions: tuple[Definition, ...] = ()
    assumptions: tuple[tuple, ...] = ()
    omitted_axioms: tuple[int, ...] = ()
    category_tag: str | None = None

    def __post_init__(self):
        if self.family not in ALL_FAMILIES or not self.topic or not self.template:
            raise ValueError("invalid question family or template")
        if (self.category_tag is not None and self.category_tag not in DERIVED_STRUCTURE_TAGS
                or self.family == "derived_structure" and self.category_tag is None):
            raise ValueError("derived structure questions need a valid category tag")
        if len({d.symbol for d in self.definitions}) != len(self.definitions):
            raise ValueError("duplicate definition")
        validate_identity(self.claim, {"⋆": 2, **{d.symbol: len(d.parameters) for d in self.definitions}})
        for law in self.assumptions:
            validate_identity(law)
        object.__setattr__(self, "assumptions", tuple(sorted({identity_equivalence_key(f) for f in self.assumptions})))
        if (any(type(i) is not int or i < 1 for i in self.omitted_axioms)
                or len(set(self.omitted_axioms)) != len(self.omitted_axioms)):
            raise ValueError("omitted axiom numbers must be distinct positive integers")
        object.__setattr__(self, "omitted_axioms", tuple(sorted(self.omitted_axioms)))
        if (self.family == "assumptions") != bool(self.assumptions):
            raise ValueError("assumption questions must have additional laws; other subjects must not")
        if (self.family == "axiom_ablation") != bool(self.omitted_axioms):
            raise ValueError("axiom-ablation questions must omit base axioms; other subjects must not")
        validate_identity(self.expanded)

    @property
    def expanded(self):
        definitions = {d.symbol: d for d in self.definitions}

        def expand(term):
            if term[0] == "var":
                return term
            arguments = tuple(expand(t) for t in term[2:])
            if term[1] == "⋆":
                return ("op", "⋆", *arguments)
            definition = definitions[term[1]]
            return instantiate_term(definition.body, dict(zip(definition.parameters, arguments)))

        return ("eq", *(expand(t) for t in self.claim[1:]))

    @property
    def key(self):
        formula = identity_equivalence_key(self.expanded)
        if not self.omitted_axioms:
            return self.assumptions, formula
        return ("omitted_axioms", self.omitted_axioms), self.assumptions, formula

    @property
    def premise_scope(self):
        return self.omitted_axioms, self.assumptions

    def id_for(self, theory):
        return digest((theory.id, self.key))

    def premises(self, theory):
        if any(i > len(theory.axioms) for i in self.omitted_axioms):
            raise ValueError("question omits an axiom not present in its theory")
        omitted = set(self.omitted_axioms)
        return tuple(a for i, a in enumerate(theory.axioms, 1) if i not in omitted) + axioms(self.assumptions, "H")

    @property
    def text(self):
        def term(value):
            if value[0] == "var":
                return value[1]
            if value[1] == "⋆":
                return f"({term(value[2])} * {term(value[3])})"
            return f"{value[1]}({', '.join(term(t) for t in value[2:])})"

        def equation(value):
            return f"{term(value[1])} = {term(value[2])}"

        lines = []
        if self.omitted_axioms:
            labels = ", ".join(f"A{i}" for i in self.omitted_axioms)
            lines.append(f"For this question, do not assume {labels}; use only the remaining displayed base axioms.")
        if self.assumptions:
            lines.append("Additional laws, imposed on the entire model (universally quantified):")
            lines.extend(equation(f) for f in self.assumptions)
        for d in self.definitions:
            lines.append(f"Define {d.symbol}({', '.join(d.parameters)}) = {term(d.body)}.")
        if self.omitted_axioms:
            lines.append("Does the following identity hold in every model satisfying the remaining base axioms?")
        else:
            lines.append("Does the following identity hold in every model satisfying the axioms"
                         + (" and the displayed additional laws?" if self.assumptions else "?"))
        lines.append(equation(self.claim))
        return "\n".join(lines).replace("⋆", "*")


@dataclass(frozen=True)
class Question:
    candidate: Candidate
    evidence: EntailmentCheck
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.evidence.conclusion != self.candidate.expanded:
            raise ValueError("question definition expansion disagrees with evidence")
        if self.evidence.status not in ("proved", "refuted"):
            raise ValueError("scored questions require a definitive proof result or checked countermodel")

    @property
    def answer(self):
        return "follows" if self.evidence.status == "proved" else "does_not_follow"

    @property
    def track(self):
        """Private scoring track, not a claim about the receiver's reasoning process."""
        return "deduction" if self.evidence.status == "proved" else "refutation"


def candidate_from_record(record):
    return Candidate(
        record["family"], record["topic"], record["template"], freeze(record["claim"]),
        tuple(Definition(d["symbol"], tuple(d["parameters"]), freeze(d["body"]))
              for d in record["definitions"]),
        freeze(record["assumptions"]), tuple(record.get("omitted_axioms", ())),
        record.get("category_tag"))
