from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from equational.experiments_diversity.rank_frequency import rank_frequency
from equational.experiments_diversity.rank_frequency_bootstrap import theory_bootstrap, write_bootstrap


def example(theories=2):
    runs, queries = [], []
    for model in ("a", "b"):
        for theory in range(theories):
            name = f"{model}-{theory}"
            runs.append({"run_id": name, "theory_id": str(theory), "condition_id": "c", "model": model})
            keys = ["x", "x"] if theory % 2 == 0 else ["x", "y"]
            queries.extend({"run_id": name, "request_key": key} for key in keys)
    return rank_frequency(runs, queries)


class RankFrequencyBootstrapTests(unittest.TestCase):
    def test_exact_percentiles_of_hand_calculated_theory_means(self):
        source = example()
        untouched = deepcopy(source)
        result = theory_bootstrap(source)
        self.assertEqual(source, untouched)
        self.assertEqual(result["conditions"][0]["method"], "exhaustive")
        self.assertEqual(result["conditions"][0]["resamples"], 4)
        # The four equally likely means at rank 1 are 1, .75, .75, .5.
        # Rank 2 is zero-filled in the first theory before averaging.
        for model in ("a", "b"):
            first, second = [r for r in result["call_rank_bootstrap"] if r["model"] == model]
            self.assertEqual(first["mean_proportion"], .75)
            self.assertAlmostEqual(first["lower_95"], .51875)
            self.assertAlmostEqual(first["upper_95"], .98125)
            self.assertEqual(second["mean_proportion"], .25)
            self.assertAlmostEqual(second["lower_95"], .01875)
            self.assertAlmostEqual(second["upper_95"], .48125)

    def test_monte_carlo_is_reproducible_and_shared_theories_are_used(self):
        source = example(6)
        first = theory_bootstrap(source, resamples=80, seed=12)
        self.assertEqual(first, theory_bootstrap(source, resamples=80, seed=12))
        self.assertEqual(first["conditions"][0]["method"], "monte_carlo")
        self.assertEqual(first["conditions"][0]["resamples"], 80)
        self.assertEqual(first["conditions"][0]["seed"], 12)
        bounds = [[(r["lower_95"], r["upper_95"]) for r in first["call_rank_bootstrap"] if r["model"] == model]
                  for model in ("a", "b")]
        self.assertEqual(bounds[0], bounds[1])
        # An unmatched cell must not enter the shared-theory bootstrap.
        extra = {**source["call_rank_cells"][0], "theory_id": "unmatched", "included_in_mean": False}
        source["call_rank_cells"].append(extra)
        self.assertEqual(first, theory_bootstrap(source, resamples=80, seed=12))

    def test_rejects_ambiguous_cells_and_insufficient_theories(self):
        source = example()
        source["call_rank_cells"].append({**source["call_rank_cells"][0], "condition_id": "different"})
        with self.assertRaisesRegex(ValueError, "multiple original conditions"):
            theory_bootstrap(source)
        with self.assertRaisesRegex(ValueError, "at least two"):
            theory_bootstrap(example(1))
        with self.assertRaisesRegex(ValueError, "no shared"):
            theory_bootstrap(rank_frequency([], []))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            theory_bootstrap(example(), resamples=0)

    def test_rejects_stale_means_and_incomplete_model_matches(self):
        source = example()
        source["call_rank_mean"][0]["mean_proportion"] += .1
        with self.assertRaisesRegex(ValueError, "saved mean disagrees"):
            theory_bootstrap(source)
        source = example()
        source["call_rank_cells"][0]["included_in_mean"] = False
        with self.assertRaisesRegex(ValueError, "same included theories"):
            theory_bootstrap(source)

    def test_writes_separate_plot_and_preserves_source(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "rank_frequency.json"
            text = json.dumps(example())
            source.write_text(text)
            output = Path(directory) / "bootstrap"
            result = write_bootstrap(source, output=output)
            self.assertEqual(source.read_text(), text)
            self.assertEqual(json.loads((output / "bootstrap.json").read_text()), result)
            for name in ("call_rank_bootstrap.csv", "call_rank_bootstrap_C01.png", "call_rank_bootstrap_C01.pdf", "report.md"):
                self.assertGreater((output / name).stat().st_size, 0)
            with self.assertRaisesRegex(ValueError, "must be new"):
                write_bootstrap(source, output=output)


if __name__ == "__main__":
    unittest.main()
