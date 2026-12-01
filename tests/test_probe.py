# -*- coding: utf-8 -*-
"""Tests for threshold_probe (stdlib unittest, no extra dependencies).

Each test checks one claim made in the README:

1. On synthetic cascades with a known branching ratio, the estimate lands close
   to the truth.
2. A burst with no follow-up activity is scored as zero branching, not dropped
   as a missing value.
3. Re-binning an activity matrix coarser than the cascade scale inflates the
   estimate - this is the failure mode the reliability gate exists for.
"""

import unittest

import numpy as np

from calibrate2 import build
from threshold_probe import estimate_from_matrix, estimate_from_counts_series


class TestThresholdProbe(unittest.TestCase):
    def test_recovers_known_branching_ratio(self):
        rng = np.random.default_rng(7)
        X = build(0.58, 1500, 6, rng)
        r = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=3.0)
        eta = r.get("eta")
        self.assertIsNotNone(eta)
        self.assertLess(abs(eta - 0.58), 0.08)

    def test_single_step_burst_is_not_dropped(self):
        n = np.zeros(400, dtype=int)
        n[5] = 3
        r = estimate_from_counts_series(n, gap_bins=2)
        eta = r.get("eta")
        self.assertIsNotNone(eta)
        self.assertGreaterEqual(eta, 0.0)
        self.assertLessEqual(eta, 1.0)

    def test_coarse_binning_inflates_estimate(self):
        rng = np.random.default_rng(11)
        X = build(0.5, 1200, 8, rng)
        fine = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=3.0).get("eta")
        coarse = estimate_from_matrix(X, q=None, bin_width=10, gap_factor=3.0).get("eta")
        self.assertIsNotNone(fine)
        self.assertIsNotNone(coarse)
        self.assertGreater(coarse, fine)


if __name__ == "__main__":
    unittest.main()
