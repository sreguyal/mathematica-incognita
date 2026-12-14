from unittest.mock import patch
import unittest

from equational.certification.certifier import CertificationSettings, Certifier
from equational.certification.evidence import EntailmentCheck
from equational.semantics.enumeration import find_essential_binary_model
from equational.semantics.tables import binary_arguments_are_essential, model_from_table
from equational.syntax.identities import parse_identity
from equational.theories.catalogue import AxiomCatalogue
from equational.theories.records import Theory, theory_record
from equational.theories.selection.essential_models import check_essential_model
from equational.theories.selection.bounded_rewrites import (
    BoundedRewriteSettings,
    _filter_result,
)
from equational.theories.selection.familiarity import check_nonassociative
from equational.theories.selection.independence import check_axiom_independence
from equational.theories.selection.model_diversity import (
    ModelDiversitySettings,
    _Jaccard,
    select_model_diverse,
)
from equational.theories.selection.mirrors import deduplicate_mirrors


FAST = CertificationSettings(max_carrier_size=5, solver_timeout_ms=1000,
                             proof_seconds=.1, vampire_timeout_seconds=1)


def theory(name, *laws):
    return Theory(name, tuple(parse_identity(law) for law in laws))


def common_profiles(theories):
    # All fixtures have compound terms on both sides, so this is a shared model.
    constant = tuple((0, 0, 0, 0) for _ in range(4))
    return {t.id: {"theory": theory_record(t), "tables": ((4, constant),), "sizes": []}
            for t in theories}


def equivalent_presentations():
    return (
        theory("first", "(x*x)*y=(x*y)*x", "(x*x)*y=y*x"),
        theory("equivalent", "(x*x)*y=(x*y)*x", "(x*y)*x=y*x"),
    )


def larger_model_pair():
    # The exact size-2/3 model sets coincide; this size-5 model separates them.
    left = equivalent_presentations()[0]
    right = theory("different", "(x*x)*y=(y*x)*x", "x*(x*y)=y*x")
    witness = ((0, 0, 3, 4, 2), (0, 0, 3, 4, 2), (4, 4, 2, 0, 3),
               (2, 2, 4, 3, 0), (3, 3, 0, 2, 4))
    return (left, right), witness


class TheorySelectionTests(unittest.TestCase):
    def select_from_profiles(self, theories, profiles):
        with patch("equational.theories.selection.model_diversity._sample_profiles", return_value=profiles):
            return select_model_diverse(
                {"theories": [theory_record(t) for t in theories]},
                settings=ModelDiversitySettings(count=len(theories)))

    def assert_distinction_replays(self, result, theories):
        by_id = {t.id: t for t in theories}
        for pair in result["selected_pairwise_distances"]:
            witness = pair["distinction"]["witness"]
            model = model_from_table(witness["table"])
            self.assertTrue(all(model.satisfies(f) for f in by_id[witness["satisfies"]].formulas))
            self.assertFalse(all(model.satisfies(f) for f in by_id[witness["violates"]].formulas))

    def test_exact_small_models_allow_selection_when_large_samples_coincide(self):
        theories = (theory("commutative", "x*y=y*x"),
                    theory("associative", "(x*y)*z=x*(y*z)"))
        with patch("equational.theories.selection.model_diversity.Certifier.check") as check:
            result = self.select_from_profiles(theories, common_profiles(theories))
        check.assert_not_called()
        self.assertEqual(result["shortfall"], 0)
        pair, = result["selected_pairwise_distances"]
        self.assertEqual(pair["jaccard_distance"], 0)
        self.assertEqual(pair["distinction"]["method"], "exact_size_2_3")
        self.assert_distinction_replays(result, theories)

    def test_larger_model_distinguishes_matching_small_profiles_without_prover(self):
        theories, witness = larger_model_pair()
        profiles = common_profiles(theories)
        profiles[theories[1].id]["tables"] += ((5, witness),)
        with patch("equational.theories.selection.model_diversity.Certifier.check") as check:
            result = self.select_from_profiles(theories, profiles)
        check.assert_not_called()
        self.assertEqual(result["pairwise_screening"]["distinct_small_model_profiles"], 1)
        self.assertEqual(result["shortfall"], 0)
        pair, = result["selected_pairwise_distances"]
        self.assertEqual(pair["distinction"]["method"], "sampled_size_4_5")
        self.assert_distinction_replays(result, theories)

    def test_equivalent_bases_require_proofs_in_both_directions(self):
        theories = equivalent_presentations()
        result = self.select_from_profiles(theories, common_profiles(theories))
        self.assertEqual(result["theories"], [theory_record(theories[0])])
        self.assertEqual(result["shortfall"], 1)
        self.assertEqual(result["equivalent_candidates"], {theories[1].id: theories[0].id})
        comparison, = result["pairwise_screening"]["entailment_checks"]
        self.assertEqual(comparison["status"], "equivalent")
        self.assertEqual(len(comparison["directions"]), 2)
        for direction in comparison["directions"]:
            self.assertEqual(len(direction["checks"]), 2)
            self.assertTrue(all(check["status"] == "proved" for check in direction["checks"]))

    def test_one_proved_direction_and_one_unknown_do_not_establish_equivalence(self):
        theories = equivalent_presentations()
        real_check = Certifier(FAST).check

        def bounded_check(premises, conclusion):
            if premises == theories[0].axioms:
                return real_check(premises, conclusion)
            return EntailmentCheck(premises, conclusion, "unresolved", "test_timeout", detail="timeout")

        with patch("equational.theories.selection.model_diversity.Certifier.check", side_effect=bounded_check):
            result = self.select_from_profiles(theories, common_profiles(theories))
        self.assertEqual(result["shortfall"], 1)
        self.assertEqual(result["equivalent_candidates"], {})
        comparison, = result["pairwise_screening"]["entailment_checks"]
        self.assertEqual(comparison["status"], "unresolved")
        self.assertEqual({check["status"] for d in comparison["directions"] for check in d["checks"]},
                         {"proved", "unresolved"})

    def test_fallback_countermodel_certifies_distinction_despite_unknown_direction(self):
        theories, witness = larger_model_pair()
        model = model_from_table(witness)

        def bounded_check(premises, conclusion):
            if all(model.satisfies(a.formula) for a in premises) and not model.satisfies(conclusion):
                return EntailmentCheck(premises, conclusion, "refuted", "test_countermodel", countermodel=witness)
            return EntailmentCheck(premises, conclusion, "unresolved", "test_timeout", detail="timeout")

        with patch("equational.theories.selection.model_diversity.Certifier.check", side_effect=bounded_check):
            result = self.select_from_profiles(theories, common_profiles(theories))
        self.assertEqual(result["shortfall"], 0)
        self.assertEqual(result["equivalent_candidates"], {})
        pair, = result["selected_pairwise_distances"]
        self.assertEqual(pair["jaccard_distance"], 0)
        self.assertEqual(pair["distinction"]["method"], "mutual_entailment")
        self.assert_distinction_replays(result, theories)

    def test_sampled_model_jaccard_uses_shared_probe_union(self):
        left = Theory("left", (parse_identity("x*y=x"),))
        right = Theory("right", (parse_identity("x*y=y"),))
        left_table = ((0, 0), (1, 1))
        right_table = ((0, 1), (0, 1))
        profiles = {
            left.id: {"theory": {"name": left.name, "formulas": left.formulas,
                                  "id": left.id}, "tables": ((2, left_table),)},
            right.id: {"theory": {"name": right.name, "formulas": right.formulas,
                                   "id": right.id}, "tables": ((2, right_table),)},
        }
        self.assertEqual(_Jaccard(profiles).distance(left.id, right.id), 1.0)

    def test_bounded_rewrite_defaults_require_volume_and_depth(self):
        settings = BoundedRewriteSettings()
        profile = {"nontrivial_consequence_count": 49,
                   "nontrivial_counts_by_distance": {str(i): int(i == 5)
                                                      for i in range(1, 21)}}
        last, rejected = _filter_result(profile, settings)
        self.assertEqual(last, 5)
        self.assertEqual(rejected, ["too_few_nontrivial_consequences",
                                    "saturates_too_early"])
        profile["nontrivial_consequence_count"] = 50
        profile["nontrivial_counts_by_distance"]["6"] = 1
        self.assertEqual(_filter_result(profile, settings), (6, []))

    def test_mirror_presentations_share_one_representative(self):
        left = Theory("left", (parse_identity("(x*y)*z=x*(y*z)"),
                               parse_identity("x*(x*y)=x*y")))
        right = Theory("right", (parse_identity("z*(y*x)=(z*y)*x"),
                                 parse_identity("(y*x)*x=y*x")))
        kept, duplicates = deduplicate_mirrors((left, right))
        self.assertEqual(kept, (left,))
        self.assertEqual(duplicates, {right.id: left.id})

    def test_independence_and_associativity_are_separate_filters(self):
        theory = Theory("commutative-idempotent", (
            parse_identity("x*y=y*x"), parse_identity("x*x=x")))
        catalogue = AxiomCatalogue()
        checker = Certifier(FAST)
        self.assertEqual(check_axiom_independence(theory, catalogue, checker)["status"],
                         "independent")
        self.assertEqual(check_nonassociative(theory, catalogue, checker)["status"],
                         "nonassociative")

    def test_fixed_carrier_essential_witness_supports_size_four(self):
        theory = Theory("commutative", (parse_identity("x*y=y*x"),))
        table = find_essential_binary_model(theory.axioms, carrier_size=4,
                                            solver_timeout_ms=2000)
        self.assertIsNotNone(table)
        self.assertTrue(binary_arguments_are_essential(table))
        self.assertTrue(all(model_from_table(table).satisfies(a.formula)
                            for a in theory.axioms))

    def test_essential_filter_checks_four_then_five_after_small_sizes(self):
        theory = Theory("projection", (parse_identity("x*y=x"),))
        table = ((0, 0, 1, 1), (0, 1, 0, 1),
                 (1, 0, 1, 0), (1, 1, 0, 0))
        with patch("equational.theories.selection.essential_models.essential_witness",
                   return_value=None), patch(
                       "equational.theories.selection.essential_models.find_essential_binary_model",
                       side_effect=(table,)) as find:
            result = check_essential_model(theory, AxiomCatalogue(), solver_timeout_ms=1000)
        self.assertEqual(result["status"], "found")
        self.assertEqual(result["carrier_size"], 4)
        self.assertEqual(find.call_args.kwargs["carrier_size"], 4)


if __name__ == "__main__":
    unittest.main()
