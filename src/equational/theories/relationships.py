"""Theories — relationships."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from equational.certification.context import EvaluationContext
from equational.certification.evidence import EntailmentCheck
from equational.certification.settings import SolverSettings
from equational.certification.solvers import check_entailment
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.semantics.tables import model_from_table
from equational.syntax.axioms import AxiomKind, AxiomSpec
from equational.syntax.formulas import collect_vars, identity_equivalence_key


@dataclass(frozen=True)
class StructureGroup:
    """An axiom presentation for pairwise implication checks."""

    id: str
    axioms: tuple[tuple, ...]


def _basis(axioms):
    return tuple(sorted(identity_equivalence_key(a.formula) for a in axioms))


@dataclass(frozen=True)
class TheoryImplication:
    """Source entails every target axiom, or a checked obstruction/unknown."""

    source_id: str
    target_id: str
    status: str
    axiom_checks: tuple[EntailmentCheck, ...]

    def __post_init__(self) -> None:
        statuses = {check.status for check in self.axiom_checks}
        expected = (
            "refuted" if "refuted" in statuses else
            "proved" if statuses == {"proved"} else "unresolved"
        )
        if not self.axiom_checks or self.status != expected:
            raise ValueError("theory implication disagrees with its axiom evidence")


@dataclass(frozen=True)
class TheoryRelation:
    left_entails_right: TheoryImplication
    right_entails_left: TheoryImplication

    def __post_init__(self) -> None:
        left, right = self.left_entails_right, self.right_entails_left
        if left.source_id == left.target_id or (
            left.source_id, left.target_id
        ) != (right.target_id, right.source_id):
            raise ValueError("theory relation must check the same two endpoints")

    @property
    def kind(self) -> str:
        return {
            ("proved", "proved"): "siblings",
            ("proved", "refuted"): "left_child",
            ("refuted", "proved"): "right_child",
            ("refuted", "refuted"): "incomparable",
        }.get((self.left_entails_right.status, self.right_entails_left.status), "unresolved")


@dataclass(frozen=True)
class FamilyMembership:
    structure_id: str
    axioms: tuple[tuple, ...]
    sibling_ids: tuple[str, ...]
    parent_ids: tuple[str, ...]
    child_ids: tuple[str, ...]


@dataclass(frozen=True)
class FamilyStructureAnalysis:
    settings: SolverSettings
    structures: tuple[FamilyMembership, ...]
    relations: tuple[TheoryRelation, ...]
    solver_queries: int

    def __post_init__(self) -> None:
        bases = {s.structure_id: s.axioms for s in self.structures}
        if len(bases) != len(self.structures):
            raise ValueError("duplicate family structure ID")
        pairs = set()
        for relation in self.relations:
            pair = frozenset((relation.left_entails_right.source_id, relation.left_entails_right.target_id))
            if pair in pairs or not pair <= bases.keys():
                raise ValueError("duplicate or unknown family relation endpoints")
            pairs.add(pair)
            for direction in (relation.left_entails_right, relation.right_entails_left):
                conclusions = {identity_equivalence_key(c.conclusion) for c in direction.axiom_checks}
                required = set(bases[direction.target_id])
                if not conclusions <= required or any(
                    _basis(c.premises) != bases[direction.source_id] for c in direction.axiom_checks
                ):
                    raise ValueError("family evidence belongs to a different presentation")
                if direction.status == "proved" and conclusions != required:
                    raise ValueError("theory implication must prove every target axiom")
        if len(pairs) != len(bases) * (len(bases) - 1) // 2:
            raise ValueError("family analysis must retain every presentation comparison")
        expected = _memberships(tuple(StructureGroup(s.structure_id, s.axioms) for s in self.structures), self.relations)
        if self.structures != expected:
            raise ValueError("family membership disagrees with certified relationships")


def _memberships(structures, relations):
    # Certified implication paths also establish relationships. Direct query
    # evidence stays in relations; these lists include its logical closure.
    reachable = {s.id: {s.id} for s in structures}
    refutations = set()
    for relation in relations:
        for d in (relation.left_entails_right, relation.right_entails_left):
            if d.status == "proved":
                reachable[d.source_id].add(d.target_id)
            elif d.status == "refuted":
                refutations.add((d.source_id, d.target_id))
    for middle in reachable:
        for source in reachable:
            if middle in reachable[source]:
                reachable[source].update(reachable[middle])
    # If U does not entail V, no weakening of U entails a strengthening of V.
    negative = {
        (weaker, stronger)
        for source, target in refutations
        for weaker in reachable[source]
        for stronger in reachable if target in reachable[stronger]
    }
    if any(target in reachable[source] for source, target in negative):
        raise ValueError("countermodel contradicts certified implication paths")
    parents = {s.id: {p for p in reachable[s.id] if (p, s.id) in negative} for s in structures}
    children = {s.id: {c for c in parents if s.id in parents[c]} for s in structures}
    return tuple(FamilyMembership(
        s.id, s.axioms, tuple(sorted(t for t in reachable[s.id] if t != s.id and s.id in reachable[t])),
        tuple(sorted(parents[s.id])), tuple(sorted(children[s.id])),
    ) for s in structures)


def analyze_family_structure(
    structures: tuple[StructureGroup, ...],
    *,
    settings: SolverSettings = SolverSettings(),
    context: EvaluationContext | None = None,
    checker=None,
) -> FamilyStructureAnalysis:
    """Check both implication directions for every pair of merged presentations.

    Presentations are compared in stable ID order. The shared certification
    context reuses positive evidence, checked countermodels, and exact model
    tables. Unknown outcomes do not establish a relationship.
    """

    checker = checker or check_entailment
    structures = tuple(sorted(structures, key=lambda s: s.id))
    if len({s.id for s in structures}) != len(structures):
        raise ValueError("family analysis requires distinct structure IDs")
    if not isinstance(settings, SolverSettings):
        raise ValueError("family analysis requires entailment settings")
    cache, models = {}, {}
    context = context or EvaluationContext()

    def remember(check):
        context.remember(check)
        key = (_basis(check.premises), identity_equivalence_key(check.conclusion))
        previous = cache.get(key)
        if previous is not None and {previous.status, check.status} == {"proved", "refuted"}:
            raise ValueError("conflicting entailment evidence for the same family query")
        if check.status != "unresolved":
            cache[key] = check

    for structure in structures:
        if not structure.axioms:
            raise ValueError("family analysis requires axiom presentations")

    premises = {s.id: tuple(
        AxiomSpec(f"family_axiom_{i}", AxiomKind.IDENTITY, formula, "Family implication premise.")
        for i, formula in enumerate(s.axioms)
    ) for s in structures}
    solver_queries = 0

    def cheap(source, formula):
        key = (source.axioms, formula)
        if key in cache and cache[key].status != "unresolved":
            return cache[key]
        source_axioms = premises[source.id]
        if formula in source.axioms:
            axiom = next(a for a in source_axioms if a.formula == formula)
            proof = EquationalDerivation(
                (formula[1], formula[2]),
                (RewriteStep(axiom.id, tuple((v, ("var", v)) for v in sorted(collect_vars(formula)))),),
            )
            result = EntailmentCheck(source_axioms, formula, "proved", "rewrite_replay", proof=proof)
        else:
            result = next((
                EntailmentCheck(source_axioms, formula, "refuted", "family_model_screen", countermodel=table)
                for table, model in models.get(source.axioms, ()) if not model.satisfies(formula)
            ), None)
        if result is not None:
            remember(result)
        return result

    def implication(source, destination):
        nonlocal solver_queries
        formulas = tuple(dict.fromkeys(destination.axioms))
        checks = {formula: cheap(source, formula) for formula in formulas}
        refutation = next((c for c in checks.values() if c is not None and c.status == "refuted"), None)
        if refutation is not None:
            return TheoryImplication(source.id, destination.id, "refuted", (refutation,))
        for formula in formulas:
            if checks[formula] is None:
                key = (source.axioms, formula)
                if key not in cache:
                    before = context.entailment_searches
                    result = context.check(
                        premises[source.id], formula, settings,
                        checker=checker,
                    )
                    solver_queries += context.entailment_searches - before
                    remember(result)
                    if result.countermodel is not None:
                        table = result.countermodel
                        models[source.axioms] = models.get(source.axioms, ()) + ((table, model_from_table(table)),)
                    # A new unknown is cached within this run, not across runs.
                    cache[key] = result
                checks[formula] = cache[key]
                if checks[formula].status == "refuted":
                    return TheoryImplication(source.id, destination.id, "refuted", (checks[formula],))
        status = "proved" if all(c.status == "proved" for c in checks.values()) else "unresolved"
        return TheoryImplication(source.id, destination.id, status, tuple(checks.values()))

    candidates = sorted(combinations(structures, 2), key=lambda pair: (
        pair[0].id, pair[1].id,
    ))
    relations = tuple(sorted((
        TheoryRelation(implication(left, right), implication(right, left))
        for left, right in candidates
    ), key=lambda r: (r.left_entails_right.source_id, r.left_entails_right.target_id)))
    return FamilyStructureAnalysis(settings, _memberships(structures, relations), relations, solver_queries)
