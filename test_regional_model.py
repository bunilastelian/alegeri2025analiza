import unittest

import numpy as np

from regional_model import composition, evaluate, region
from transfer_model import T1_COLS, T2_COLS


def rows(n=100):
    for i in range(n):
        row = dict(zip(T1_COLS, [i] + [0] * 9 + [100 - i]))
        row.update(zip(T2_COLS, [i, 100 - i]))
        row.update({"Județ": "BZ", "Secție": str(i), "cod_secție": i, "Localitate": "Sat"})
        for t in (1, 2):
            row.update({f"prezenta_t{t}": 100, f"voturi_valabile_t{t}": 100, f"voturi_nule_t{t}": 0})
        yield row


class RegionalTests(unittest.TestCase):
    def test_composition(self):
        np.testing.assert_allclose(composition([1, 3], 8), [.125, .375, .5])
        np.testing.assert_allclose(composition([1, 3], 2), [.25, .75, 0])

    def test_no_leakage(self):
        data = list(rows())
        first = evaluate(data)[0]
        data[4].update(zip(T2_COLS, [99, 1]))
        second = evaluate(reversed(data))[0]
        a, b = [next(r for r in results if r["cod_secție"] == 4) for results in (first, second)]
        self.assertNotEqual(a["GS observat (%)"], b["GS observat (%)"])
        for k in ("GS estimat (%)", "Limită GS jos (%)", "Limită GS sus (%)", "GS local (%)", "Lot test"):
            self.assertEqual(a[k], b[k])

    def test_folds(self):
        out, rejected, coefs = evaluate(rows())
        self.assertFalse(rejected)
        self.assertEqual(len({x["cod_secție"] for x in out}), 100)
        self.assertEqual(len(coefs), 60)
        self.assertTrue(all(x["Secții locale antrenare"] == 60 for x in out))
        self.assertLess(np.mean([x["Eroare absolută (pp)"] for x in out]), 1)
        self.assertTrue(all(0 <= x["GS estimat (%)"] <= 100 for x in out))

    def test_country_and_threshold(self):
        self.assertNotEqual(region("STRĂINĂTATE", "ITALIA"), region("STRĂINĂTATE", "SPANIA"))
        self.assertEqual(len(evaluate(rows(59))[1]), 59)
        self.assertEqual(len(evaluate(rows(60))[0]), 60)

    def test_bad_rows(self):
        data = list(rows())
        data[0]["GS_voturi_t2"] = None
        self.assertEqual(len(evaluate(data)[1]), 1)
