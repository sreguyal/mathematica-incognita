"""Generated formulas and their IDs use conventional canonical names."""

import unittest

from equational.theories.catalogue import enumerate_axioms
from equational.proofs.rewriting import identities_alpha_equivalent
from equational.syntax.formulas import canonical_variable_name
from equational.syntax.formulas import collect_vars
from equational.syntax.formulas import identity_equivalence_key


def op(left, right):
    return ('op', '⋆', left, right)


def fold(terms):
    result, *rest = terms
    for term in rest:
        result = op(result, term)
    return result


class VariableNamingTests(unittest.TestCase):
    def test_canonical_names_preserve_equivalence_and_sharing(self):
        for count in (1, 2, 3, 4, 12):
            with self.subTest(count=count):
                old = [('var', f'input{i}') for i in range(count)]
                fresh = [('var', f'parameter{i}') for i in range(count)]
                original = ('eq', fold(old), fold(list(reversed(old))))
                renamed = ('eq', fold(fresh), fold(list(reversed(fresh))))
                key = identity_equivalence_key(original)
                self.assertEqual(collect_vars(key), {canonical_variable_name(i) for i in range(count)})
                self.assertEqual(key, identity_equivalence_key(key))
                self.assertEqual(key, identity_equivalence_key(renamed))
                self.assertEqual(key, identity_equivalence_key(('eq', original[2], original[1])))
                self.assertTrue(identities_alpha_equivalent(original, renamed))
        x, y = ('var', 'x'), ('var', 'y')
        self.assertFalse(identities_alpha_equivalent(('eq', op(x, x), x), ('eq', op(x, y), x)))

    def test_default_axiom_catalogue_has_no_numbered_v_variables(self):
        axioms = enumerate_axioms()
        self.assertEqual(len(axioms), 63)
        self.assertEqual(set().union(*(collect_vars(a.formula) for a in axioms)), {'x', 'y', 'z'})
        self.assertTrue(all(a.formula == identity_equivalence_key(a.formula) for a in axioms))
