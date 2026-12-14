import unittest

import numpy as np

from equational.evaluation.completion_bootstrap import paired_intervals
from equational.evaluation.completion_hierarchical_bootstrap import hierarchical_intervals, run_weights


class HierarchicalBootstrapTests(unittest.TestCase):
    def test_single_runs_reduce_to_theory_bootstrap(self):
        counts = np.array([[2, 0], [1, 1], [1, 1], [0, 2]])
        baseline = np.array([[.1, .2], [.7, .8]])
        guided = baseline + .1
        expected = paired_intervals(baseline, guided, counts/2)
        actual = hierarchical_intervals([p[None, :] for p in baseline],
                                        [p[None, :] for p in guided], counts,
                                        np.random.default_rng(0))
        np.testing.assert_allclose(actual, expected)

    def test_within_theory_noise_survives_identical_theory_means(self):
        counts = np.tile([1, 1], (10000, 1))
        panels = [np.array([[0.], [1.]])] * 2
        baseline, guided, gain = hierarchical_intervals(panels, panels, counts,
                                                        np.random.default_rng(0))
        self.assertEqual(baseline[0][0], .5)
        self.assertLess(baseline[1][0], .5)
        self.assertGreater(baseline[2][0], .5)
        self.assertLess(gain[1][0], 0)
        self.assertGreater(gain[2][0], 0)

    def test_unequal_repeat_counts_preserve_theory_weights(self):
        counts = np.array([[2, 0], [1, 1], [0, 2]])
        weights = run_weights(counts, [2, 3], np.random.default_rng(1))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_allclose(weights[:, :2].sum(axis=1), counts[:, 0]/2)
        np.testing.assert_allclose(weights[:, 2:].sum(axis=1), counts[:, 1]/2)
