"""Generate nearby identity mutations without assigning their truth value."""

from equational.proofs.rewriting import replace_subterm
from equational.questions.writing_utils.rewrite_mining import subterms
from equational.syntax.formulas import collect_vars, identity_equivalence_key


def near_misses(formula):
    """Generate single-leaf perturbations that preserve the identity's vocabulary."""
    variables = sorted(collect_vars(formula))
    seen = set()
    for side in (1, 2):
        for path, term in subterms(formula[side]):
            if term[0] != "var":
                continue
            for name in variables:
                if name == term[1]:
                    continue
                changed = list(formula)
                changed[side] = replace_subterm(formula[side], path, ("var", name))
                changed = tuple(changed)
                key = identity_equivalence_key(changed)
                if (key not in seen and changed[1] != changed[2]
                        and collect_vars(changed) == set(variables)):
                    seen.add(key)
                    yield changed
