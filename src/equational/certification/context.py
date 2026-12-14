"""Certification — context."""

from __future__ import annotations

from equational.certification.evidence import EntailmentCheck
from equational.semantics.enumeration import ModelTableCharacterization
from equational.semantics.tables import model_from_table
from equational.syntax.formulas import identity_equivalence_key


def axiom_basis(axioms):
    """Presentation identity, preserving repeated axiom entries."""
    return tuple(sorted(identity_equivalence_key(a.formula) for a in axioms))


def entailment_key(axioms, conclusion):
    # Repeated assumptions do not affect entailment.
    return frozenset(axiom_basis(axioms)), identity_equivalence_key(conclusion)


class EvaluationContext:
    """One batch's searches; no global state or implicit persistence.

    Positive/negative certificates are independent of budgets. Unknown answers
    are reused only for the same solver settings.
    """

    def __init__(self):
        self.evidence = {}
        self.unknowns = {}
        self.models = {}
        self.countermodels = set()
        self.entailment_searches = 0

    def remember(self, check):
        if check.status == "unresolved":
            return
        key = entailment_key(check.premises, check.conclusion)
        previous = self.evidence.get(key)
        if previous is not None and previous.status != check.status:
            raise ValueError("conflicting entailment evidence for the same query")
        self.evidence.setdefault(key, check)
        if check.countermodel is not None:
            self.countermodels.add(check.countermodel)
        for support in check.support:
            self.remember(support)

    def add_models(self, pools):
        for pool in pools:
            if not isinstance(pool, ModelTableCharacterization):
                raise ValueError("shared exact models require complete, unfiltered model-table characterizations")
            key = axiom_basis(pool.public_axioms), pool.carrier_size
            previous = self.models.get(key)
            if previous is not None and previous.fingerprint != pool.fingerprint:
                raise ValueError("conflicting exact model pools for the same structure")
            self.models.setdefault(key, pool)

    def model_tables(self, axioms, *, carrier_sizes, solver_timeout_ms, enumerate_models):
        basis = axiom_basis(axioms)
        missing = tuple(size for size in carrier_sizes if (basis, size) not in self.models)
        if missing:
            self.add_models(enumerate_models(
                axioms, carrier_sizes=missing, solver_timeout_ms=solver_timeout_ms,
            ))
        return tuple(self.models[basis, size] for size in carrier_sizes)

    def check(self, premises, conclusion, settings, *, checker, model_tables=(), proof=None):
        self.add_models(model_tables)
        key = entailment_key(premises, conclusion)
        budget = settings  # Include backend mode and countermodel-only searches in unknown caching.
        previous = self.evidence.get(key)
        if previous is not None:
            if previous.premises == premises and previous.conclusion == conclusion:
                return previous
            if previous.status == "refuted":
                return EntailmentCheck(premises, conclusion, "refuted", "shared_countermodel",
                                       countermodel=previous.countermodel)
            return EntailmentCheck(premises, conclusion, "proved", "identity_normalization", support=(previous,))
        # A previously found table can refute another query only after checking
        # every assumption of that query. In particular, theory proofs cannot
        # silently become target-only proofs.
        pools = tuple(pool for (basis, _), pool in sorted(self.models.items())
                      if frozenset(basis) == key[0])
        tables = self.countermodels | {t for pool in pools for t in pool.satisfying_nonisomorphic_models}
        for table in sorted(tables):
            model = model_from_table(table)
            if all(model.satisfies(a.formula) for a in premises) and not model.satisfies(conclusion):
                result = EntailmentCheck(premises, conclusion, "refuted", "shared_countermodel", countermodel=table)
                self.remember(result)
                return result
        if proof is None and (key, budget) in self.unknowns:
            previous = self.unknowns[key, budget]
            if previous.premises == premises and previous.conclusion == conclusion:
                return previous
            # Unknown is a search outcome, not a transferable certificate.
            return EntailmentCheck(premises, conclusion, "unresolved", previous.backend, detail=previous.detail)
        self.entailment_searches += 1
        result = checker(premises, conclusion, settings, model_tables=pools, proof=proof)
        if result.status == "unresolved":
            self.unknowns[key, budget] = result
        else:
            self.remember(result)
        return result
