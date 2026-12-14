import unittest

from equational.experiments_diversity.rank_frequency import profile_condition_id, rank_frequency


def run(name, theory="t1", model="a", condition="c", status="succeeded"):
    return {"run_id": name, "theory_id": theory, "theory_name": theory,
            "condition_id": condition, "model": model, "status": status}


def calls(run_id, *keys):
    return [{"run_id": run_id, "request_key": key} for key in keys]


class RankFrequencyTests(unittest.TestCase):
    def test_cross_theory_profiles_match_saved_instructions_and_settings(self):
        settings = {"checker_quota": 30, "reasoning": "medium", "output_token_budget": 30000}
        first = profile_condition_id({**settings, "prompt_sha256": "first"}, "Explore:\nAXIOMS A", "AXIOMS A")
        second = profile_condition_id({**settings, "prompt_sha256": "second"}, "Explore:\nAXIOMS B", "AXIOMS B")
        self.assertEqual(first, second)
        self.assertNotEqual(first, profile_condition_id(settings, "Explore differently:\nAXIOMS B", "AXIOMS B"))
        self.assertNotEqual(first, profile_condition_id({**settings, "checker_quota": 10}, "Explore:\nAXIOMS B", "AXIOMS B"))
        a, b = run("a", theory="ta", condition="theory-a"), run("b", theory="tb", condition="theory-b")
        a["profile_condition_id"], b["profile_condition_id"] = first, second
        report = rank_frequency([a, b], calls("a", "x") + calls("b", "y", "z"))
        self.assertEqual([r["theories"] for r in report["call_rank_mean"]], [2, 2])
        self.assertEqual([r["mean_proportion"] for r in report["call_rank_mean"]], [.75, .25])

    def test_counts_occurrences_across_runs_including_repeats_and_partial_runs(self):
        runs = [run("one"), run("two", status="failed"), run("empty", status="failed")]
        report = rank_frequency(runs, calls("one", "entail", "entail", "table-a", None)
                                + calls("two", "entail", "table-b", "unresolved"))
        cell = report["call_rank_cells"][0]
        self.assertEqual((cell["runs"], cell["submissions"], cell["counted_calls"],
                          cell["excluded_calls"], cell["unique_calls"]), (3, 7, 6, 1, 4))
        rows = report["call_rank_frequency"]
        self.assertEqual([(r["rank"], r["request_key"], r["occurrences"]) for r in rows],
                         [(1, "entail", 3), (2, "table-a", 1), (3, "table-b", 1), (4, "unresolved", 1)])
        self.assertEqual(rows[0]["proportion"], .5)
        self.assertAlmostEqual(sum(r["proportion"] for r in rows), 1)

    def test_normalizes_before_equal_theory_average_and_zero_fills_missing_ranks(self):
        runs = [run("large", theory="large"), run("small", theory="small")]
        queries = calls("large", *(["x"] * 9 + ["y"])) + calls("small", "z")
        report = rank_frequency(runs, queries)
        rows = report["call_rank_mean"]
        # Equal theory weighting gives (.9 + 1)/2, not a call-volume-weighted mean.
        self.assertEqual([r["rank"] for r in rows], [1, 2])
        self.assertEqual([r["theories"] for r in rows], [2, 2])
        self.assertAlmostEqual(rows[0]["mean_proportion"], .95)
        self.assertAlmostEqual(rows[1]["mean_proportion"], .05)
        self.assertAlmostEqual(sum(r["mean_proportion"] for r in rows), 1)

    def test_models_use_shared_nonempty_theories_and_conditions_stay_separate(self):
        runs = [run("a1"), run("b1", model="b"),
                run("a2", theory="t2"), run("b2", theory="t2", model="b"),
                run("a3", theory="t3"), run("other", condition="other")]
        queries = (calls("a1", "x", "x") + calls("b1", "y", "z")
                   + calls("a2", "q") + calls("a3", "q") + calls("other", "u", "v", "w"))
        report = rank_frequency(runs, queries)
        cells = report["call_rank_cells"]
        self.assertEqual([cell["included_in_mean"] for cell in cells], [True, True, False, False, False, True])
        rows = [r for r in report["call_rank_mean"] if r["profile_condition_id"] == "c"]
        self.assertTrue(all(r["theories"] == 1 for r in rows))
        self.assertEqual([(r["model"], r["rank"], r["mean_proportion"]) for r in rows],
                         [("a", 1, 1), ("a", 2, 0), ("b", 1, .5), ("b", 2, .5)])
        other = [r for r in report["call_rank_mean"] if r["profile_condition_id"] == "other"]
        self.assertEqual(len(other), 3)
        self.assertTrue(all(r["mean_proportion"] == 1 / 3 for r in other))
        empty = rank_frequency([run("empty")], [])
        self.assertEqual(empty["call_rank_frequency"], [])
        self.assertEqual(empty["call_rank_mean"], [])
        self.assertFalse(empty["call_rank_cells"][0]["included_in_mean"])


if __name__ == "__main__":
    unittest.main()
