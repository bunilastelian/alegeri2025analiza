import unittest

import numpy as np

from sector5_history import aggregate, heldout


class HistoryTests(unittest.TestCase):
    def test_vote_weighting(self):
        data = {1: dict(valid=10, votes={"A": 10}, turnout=10, registered=20),
                2: dict(valid=90, votes={"A": 0}, turnout=90, registered=180)}
        self.assertEqual(aggregate(data, [1, 2]), {"A": 10., "Prezență": 50.})

    def test_venue_exclusion(self):
        x = np.arange(12).reshape(6, 2) / 12
        y = np.arange(6) / 6
        sites = np.array(["A", "A", "B", "B", "C", "C"])
        baseline = heldout(x, y, sites, .1)
        y[:2] = 1.
        np.testing.assert_allclose(heldout(x, y, sites, .1)[:2], baseline[:2])

    def test_single_site(self):
        with self.assertRaises(ValueError):
            heldout(np.ones((2, 1)), np.ones(2), np.array(["A", "A"]), .1)
