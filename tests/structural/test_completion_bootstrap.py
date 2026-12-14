import unittest

import numpy as np

from equational.evaluation.completion_bootstrap import paired_intervals


class PairedBootstrapTests(unittest.TestCase):
    def test_pairing_preserves_constant_gain_despite_theory_variation(self):
        baseline = np.tile([[.1], [.7]], (1, 300))
        guided = baseline + .2
        # All ordered size-two draws: AA, AB, BA, BB.
        weights = np.array([[1., 0.], [.5, .5], [.5, .5], [0., 1.]])
        base, guide, gain = paired_intervals(baseline, guided, weights)
        np.testing.assert_allclose(base[0], .4)
        np.testing.assert_allclose(base[1], .1225)
        np.testing.assert_allclose(base[2], .6775)
        np.testing.assert_allclose(guide[0], .6)
        for values in gain:
            np.testing.assert_allclose(values, .2)


if __name__ == "__main__":
    unittest.main()
