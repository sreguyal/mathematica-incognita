from itertools import combinations, product
import unittest

from equational.experiments_diversity.comparison import compare_models, mixed_coverage


class ComparisonTests(unittest.TestCase):
    def test_mixed_coverage_matches_exhaustive_pools_with_empty_and_repeated_runs(self):
        sets = {"a": [{"x", "y"}, {"x"}, set()], "b": [{"y", "z"}, {"y", "z"}], "c": [{"w"}, set()]}
        for sizes in product(range(4), range(3), range(3)):
            allocation = dict(zip(sets, sizes))
            pools = product(*(list(combinations(sets[model], size)) for model, size in allocation.items()))
            counts = [len(set().union(*(items for pool in selection for items in pool))) for selection in pools]
            self.assertAlmostEqual(mixed_coverage(sets, allocation), sum(counts) / len(counts))
        self.assertEqual(mixed_coverage({}, {}), 0)
        for allocation in ({"a": 4}, {"a": -1}, {"missing": 0}, {"a": True}):
            with self.assertRaises(ValueError):
                mixed_coverage(sets, allocation)

    def test_mixtures_compare_with_best_available_model_and_switching_is_directional(self):
        runs, queries = [], []
        for model, items in {"a": {"x"}, "b": {"y"}, "c": {"x", "y", "z"}}.items():
            for repetition in range(15):
                run_id = f"{model}-{repetition}"
                runs.append({"run_id": run_id, "theory_id": "theory", "condition_id": "condition", "model": model,
                             "checks_used": len(items)})
                queries.extend({"run_id": run_id, "statement_key": item, "status": "proved", "valid_request": True,
                                "index": index} for index, item in enumerate(sorted(items), 1))
        report = compare_models(runs, queries)
        mixed = next(r for r in report["mixed_pools"] if r["view"] == "all_checks" and r["allocation"] == {"a": 5, "b": 5})
        self.assertEqual((mixed["expected_distinct"], mixed["best_single_model"], mixed["gain_over_best_single"],
                          mixed["gain_over_best_component"]), (2, "c", -1, 1))
        self.assertIsNone(mixed["expected_full_run_cost"])
        trio = next(r for r in report["mixed_pools"] if r["view"] == "all_checks" and len(r["allocation"]) == 3)
        self.assertEqual((trio["pool_size"], trio["expected_distinct"], trio["gain_over_best_single"]), (15, 3, 0))
        switches = {(r["base_model"], r["next_model"]): r for r in report["model_switches"] if r["view"] == "all_checks"}
        self.assertEqual(switches["a", "c"]["switch_gain"], 2)
        self.assertEqual(switches["c", "a"]["switch_gain"], 0)
        zero_frequency = next(r for r in report["frequency_spectrum"] if r["view"] == "all_checks"
                              and r["model"] == "a" and r["runs_containing"] == 0)
        self.assertEqual(zero_frequency["statements"], 2)

    def test_prefix_does_not_inherit_later_resolutions_and_failed_runs_remain(self):
        runs = [{"run_id": str(i), "theory_id": "theory", "condition_id": "condition", "model": "a",
                 "checks_used": 11 if i == 0 else 0, "status": "succeeded" if i == 0 else "failed"} for i in range(2)]
        queries = [{"run_id": "0", "statement_key": "x", "status": "unresolved", "valid_request": True, "index": 1},
                   {"run_id": "0", "statement_key": "x", "status": "proved", "valid_request": True, "index": 11}]
        report = compare_models(runs, queries)
        means = {r["view"]: r["expected_distinct"] for r in report["comparison_curves"] if r["pool_size"] == 1}
        self.assertEqual(means, {"all_checks": .5, "first_10_checks": 0})
        self.assertEqual(report["mixed_pools"], [])
        self.assertEqual(report["model_switches"], [])

    def test_distinct_conditions_never_form_a_mixed_pool(self):
        runs = [{"run_id": f"{model}{i}", "theory_id": "theory", "condition_id": model, "model": model,
                 "checks_used": 0} for model in ("a", "b") for i in range(15)]
        report = compare_models(runs, [])
        self.assertEqual(report["mixed_pools"], [])
        self.assertTrue(all(r["base_model"] == r["next_model"] for r in report["model_switches"]))


if __name__ == "__main__":
    unittest.main()
