"""Search for certified equational consequences by bounded rewriting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from random import Random

from equational.certification.evidence import EntailmentCheck
from equational.proofs.records import EquationalDerivation, RewriteStep
from equational.proofs.rewriting import instantiate_term, replace_subterm
from equational.syntax.axioms import AxiomKind, AxiomSpec
from equational.syntax.enumeration import bounded_terms
from equational.syntax.formulas import collect_vars, identity_equivalence_key, term_node_count


@dataclass(frozen=True)
class TheoremSettings:
    """Construction bounds, not claims about minimum proof difficulty.

    Set max_questions to zero to skip theorem generation.
    The state limit counts visited (seed, term) pairs across the whole search.
    """

    max_questions: int = 6
    min_rewrite_steps: int = 2
    max_rewrite_steps: int = 4
    max_seed_term_nodes: int = 7
    max_term_nodes: int = 9
    max_states: int = 10_000
    variable_names: tuple[str, ...] = ("x", "y", "z")
    random_seed: int = 0

    def __post_init__(self):
        if type(self.random_seed) is not int:
            raise ValueError("theorem random_seed must be an integer")
        for name in ("max_questions", "min_rewrite_steps", "max_rewrite_steps",
                     "max_seed_term_nodes", "max_term_nodes", "max_states"):
            value = getattr(self, name)
            minimum = 0 if name == "max_questions" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"theorem {name} must be an integer of at least {minimum}")
        if self.min_rewrite_steps > self.max_rewrite_steps:
            raise ValueError("theorem rewrite step bounds are inconsistent")
        if self.max_seed_term_nodes % 2 != 1 or self.max_term_nodes % 2 != 1:
            raise ValueError("binary theorem term bounds must be odd")
        if self.max_seed_term_nodes > self.max_term_nodes:
            raise ValueError("theorem term bound must include seed terms")
        if (not isinstance(self.variable_names, tuple) or not self.variable_names
                or any(not isinstance(v, str) or not v for v in self.variable_names)
                or len(set(self.variable_names)) != len(self.variable_names)):
            raise ValueError("theorem variables must be distinct nonempty names")


@dataclass(frozen=True)
class TheoremSearchResult:
    questions: tuple[EntailmentCheck, ...]
    candidate_count: int
    seeds_explored: int
    states_explored: int
    state_limit_reached: bool


def theorem_questions(
    axioms: tuple[AxiomSpec, ...], *,
    settings: TheoremSettings = TheoremSettings(),
    excluded_formulas: tuple[tuple, ...] = (),
) -> TheoremSearchResult:
    """Breadth-first axiom rewriting, keeping one predecessor per reached term.

    Each retained identity comes with an independently replayed proof. Its
    length is an upper bound on unrestricted rewrite distance: shorter paths
    may leave the construction's term envelope. No solver or difficulty search
    runs, and the presentation is never minimized or split.
    """
    if not isinstance(settings, TheoremSettings):
        raise ValueError("theorem generation needs TheoremSettings")
    if not settings.max_questions:
        return TheoremSearchResult((), 0, 0, 0, False)
    if (not axioms or len({a.id for a in axioms}) != len(axioms)
            or any(a.kind is not AxiomKind.IDENTITY
                   or collect_vars(a.formula[1]) != collect_vars(a.formula[2]) for a in axioms)):
        raise ValueError("theorem rewriting needs uniquely named regular identity axioms")
    excluded = {identity_equivalence_key(f) for f in
                (*excluded_formulas, *(a.formula for a in axioms))}
    # Neighbors are shared across seeds; predecessor maps stay local to a seed.
    neighbors = {}
    candidates = {}
    states = seeds_explored = 0
    limited = False
    seeds = list(bounded_terms(settings.variable_names, settings.max_seed_term_nodes))
    rng = Random(settings.random_seed)
    rng.shuffle(seeds)
    for seed in seeds:
        if states >= settings.max_states:
            limited = True
            break
        predecessors = {seed: None}
        queue = deque(((seed, 0),))
        states += 1
        seeds_explored += 1
        while queue and not limited:
            current, depth = queue.popleft()
            if depth >= settings.max_rewrite_steps:
                continue
            if current not in neighbors:
                neighbors[current] = tuple(_rewrites(current, axioms))
            for destination, step in neighbors[current]:
                if destination in predecessors or term_node_count(destination) > settings.max_term_nodes:
                    continue
                if states >= settings.max_states:
                    limited = True
                    break
                predecessors[destination] = (current, step)
                states += 1
                queue.append((destination, depth + 1))
                if depth + 1 < settings.min_rewrite_steps:
                    continue
                formula = ("eq", seed, destination)
                key = identity_equivalence_key(formula)
                if key in excluded:
                    continue
                previous = candidates.get(key)
                if previous is None or depth + 1 < len(previous.steps):
                    candidates[key] = _derivation(destination, predecessors)
        if limited:
            break
    questions = tuple(
        EntailmentCheck(
            axioms, ("eq", proof.nodes[0], proof.nodes[-1]), "proved", "bounded_rewrite",
            proof=proof,
            detail=(f"Generated within {settings.max_term_nodes} term nodes and "
                    f"{settings.max_rewrite_steps} rewrites. Certificate length is "
                    "an upper bound, not a certified minimum rewrite distance."),
        )
        for proof in _select(candidates, settings.max_questions, rng)
    )
    return TheoremSearchResult(questions, len(candidates), seeds_explored, states, limited)


def _rewrites(term, axioms):
    """Every nontrivial contextual application, including reverse directions."""
    seen = set()
    for path, subterm in subterms(term):
        for axiom in axioms:
            left, right = axiom.formula[1:]
            for reverse, pattern, replacement in ((False, left, right), (True, right, left)):
                bindings = {}
                if not _match(pattern, subterm, bindings):
                    continue
                destination = replace_subterm(term, path, instantiate_term(replacement, bindings))
                if destination == term or destination in seen:
                    continue
                seen.add(destination)
                yield destination, RewriteStep(axiom.id, tuple(sorted(bindings.items())), path, reverse)


def subterms(term, path=()):
    yield path, term
    if term[0] == "op":
        for index, child in enumerate(term[2:]):
            yield from subterms(child, (*path, index))


def _match(pattern, term, bindings):
    if pattern[0] == "var":
        return bindings.setdefault(pattern[1], term) == term
    return (term[0] == "op" and pattern[1] == term[1] and len(pattern) == len(term)
            and all(_match(p, t, bindings) for p, t in zip(pattern[2:], term[2:])))


def _derivation(endpoint, predecessors):
    nodes, steps = [endpoint], []
    while predecessors[nodes[-1]] is not None:
        parent, step = predecessors[nodes[-1]]
        nodes.append(parent)
        steps.append(step)
    return EquationalDerivation(tuple(reversed(nodes)), tuple(reversed(steps)))


def _select(candidates, count, rng):
    """Uniformly sample distinct identities without length or shape weighting."""
    keys = rng.sample(sorted(candidates), min(count, len(candidates)))
    return tuple(candidates[key] for key in keys)
