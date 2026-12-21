import unittest

import numpy as np

from transfer_model import DEFAULT, GROUPS, T1_COLS, T2_COLS, simulate, station_inputs, station_seed


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.first = [300, 250, 50, 50, 0, 150, 0, 0, 0, 0, 100]
        self.second = [400, 600]

    def test_exact_expectation(self):
        result, weights = simulate(self.first, self.second)
        self.assertAlmostEqual(result["GS estimat"], 580)
        self.assertAlmostEqual(result["Diferență GS (pp)"], -18)
        self.assertEqual(result["Intrări"], 100)
        self.assertEqual(weights.sum(), 1000)
        self.assertTrue(result["În afara intervalului"])

    def test_decrease(self):
        result, weights = simulate(self.first, [200, 250])
        np.testing.assert_allclose(weights[:-1], np.array(self.first) / 2)
        self.assertEqual(result["Intrări"], 0)
        self.assertAlmostEqual(result["GS estimat"], 265)

    def test_all_new(self):
        out, weights = simulate(self.first, self.second, (*DEFAULT[:-1], 100), 100)
        self.assertEqual(weights[-1], 1000)
        self.assertEqual(out["GS minim 95%"], 1000)
        self.assertEqual(out["ND maxim 95%"], 0)

    def test_complements(self):
        for rate in (0, 50, 100):
            out, weights = simulate(self.first, self.second, [rate] * len(GROUPS), 25)
            self.assertEqual(out["GS minim 95%"] + out["ND maxim 95%"], 1000)
            self.assertEqual(out["ND minim 95%"] + out["GS maxim 95%"], 1000)
            self.assertAlmostEqual(weights.sum(), 1000)
            self.assertAlmostEqual(out["GS estimat"], rate * 10)

    def test_reproducibility(self):
        seed = station_seed(["BZ", 123], 2025)
        self.assertNotEqual(seed, station_seed(["BZ", 124], 2025))
        a = simulate(self.first, self.second, seed=seed)[0]
        b = simulate(self.first, [500, 500], seed=seed)[0]
        for field in ("GS estimat", "GS minim 95%", "GS maxim 95%"):
            self.assertEqual(a[field], b[field])

    def test_bad_parameters(self):
        for args in (dict(draws=0), dict(turnover=-1), dict(rates=[101] * 12)):
            with self.assertRaises(ValueError):
                simulate(self.first, self.second, **args)

    def test_data_checks(self):
        row = dict(zip(T1_COLS, self.first))
        row.update(zip(T2_COLS, self.second))
        row.update(voturi_valabile_t1=900, voturi_valabile_t2=1000, voturi_nule_t1=1,
                   voturi_nule_t2=0, prezenta_t1=901, prezenta_t2=1000)
        self.assertEqual(station_inputs(row), [self.first, self.second])
        for key, value in [(T1_COLS[1], None), ("prezenta_t1", 900), (T2_COLS[0], 401),
                           ("voturi_valabile_t1", 0), (T1_COLS[0], 2.5)]:
            with self.assertRaises(ValueError):
                station_inputs({**row, key: value})


if __name__ == "__main__":
    unittest.main()
