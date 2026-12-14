import unittest

from equational.syntax.identities import parse_identity
from equational.theories.characterization import characterize_consequences
from equational.theories.records import Theory


def profile(*laws, intermediate_nodes=3):
    theory = Theory("fixture", tuple(parse_identity(law) for law in laws))
    return characterize_consequences(
        theory, variable_names=("x", "y"), max_conclusion_nodes=3,
        max_conclusion_depth=1, max_intermediate_nodes=intermediate_nodes,
    )


class ConsequenceCharacterizationTests(unittest.TestCase):
    def test_reflexivity_produces_no_nonreflexive_consequences(self):
        result = profile("x=x")
        self.assertEqual(result["counts_within_distance"], {"5": 0, "10": 0, "20": 0})
        self.assertEqual(result["bounded_equivalence_class_count"], 6)
        self.assertEqual(result["largest_class_fraction"], 1 / 6)

    def test_commutativity_counts_one_equation_after_renaming_and_reversal(self):
        result = profile("x*y=y*x")
        self.assertEqual(result["counts_by_distance"]["1"], 1)
        self.assertEqual(result["axiom_instance_count"], 1)
        self.assertEqual(result["nontrivial_consequence_count"], 0)
        self.assertEqual(result["counts_within_distance"], {"5": 1, "10": 1, "20": 1})
        self.assertEqual(result["largest_class_fraction"], 2 / 6)

    def test_total_collapse_has_only_one_step_consequences(self):
        result = profile("x=y")
        # Six endpoint terms, fifteen unordered pairs; variable exchange has
        # three fixed pairs, leaving (15 + 3) / 2 = 9 equation orbits.
        self.assertEqual(result["counts_by_distance"]["1"], 9)
        self.assertEqual(result["counts_within_distance"], {"5": 9, "10": 9, "20": 9})
        self.assertEqual(result["bounded_equivalence_class_count"], 1)
        self.assertEqual(result["largest_class_fraction"], 1)
        self.assertEqual(result["pairwise_collapse_density"], 1)

    def test_larger_intermediates_unlock_small_conclusions(self):
        small = profile("x*x=x", "(x*x)*y=y")
        larger = profile("x*x=x", "(x*x)*y=y", intermediate_nodes=5)
        self.assertEqual(small["counts_within_distance"]["20"], 1)
        # x*x=x, x*y=y, and x*y=y*y have distances 1, 2, and 3.
        self.assertEqual([larger["counts_by_distance"][str(d)] for d in (1, 2, 3)], [1, 1, 1])
        self.assertEqual(larger["axiom_instance_count"], 1)
        self.assertEqual(larger["nontrivial_consequence_count"], 2)
        self.assertEqual(larger["counts_within_distance"]["20"], 3)
        self.assertEqual(larger["largest_class_fraction"], 3 / 6)


if __name__ == "__main__":
    unittest.main()
