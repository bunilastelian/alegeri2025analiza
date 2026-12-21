import unittest

from concentration import audit_index, compare, distribution, holm, FLAG
from regional_model import KEYS


class ConcentrationTests(unittest.TestCase):
    def test_exact_probability_and_strata(self):
        mean, dist = distribution({"A": (4, 2), "B": (2, 1)}, {"A": 2, "B": 1})
        self.assertAlmostEqual(mean, 1.5)
        self.assertAlmostEqual(dist[3], 1 / 12)
        self.assertAlmostEqual(sum(dist), 1)

    def test_holm(self):
        rows = [{"p": p} for p in (0.03, 0.01, 0.02, None)]
        holm(rows)
        self.assertEqual([x.get("p Holm") for x in rows], [.04, .03, .04, None])

    def test_station_count(self):
        key = ("1", "BZ", "Sat", "Școală")
        report = {"details": [{"Rând CSV": 2, "Cod": code, "Diferență": 1}
                              for code in ("J", "R6", "R7")]}
        checks = audit_index([key], report)
        self.assertEqual(len(checks[key]), 2)
        row = {**dict(zip(KEYS, key)), "Regiune": "BZ", "Lot test": 1, FLAG: True,
               "Valabile T2": 200, "Abatere GS (pp)": -7, "Eroare absolută (pp)": 7}
        data = compare([row], [checks, checks])
        self.assertEqual(len(data["suprapuneri"]), 1)
        self.assertEqual(data["localitati"][0]["Suprapuneri"], 1)
        self.assertIsNone(data["localitati"][0]["p"])
        self.assertFalse(compare([{**row, "Regiune": "Diaspora / ITALIA"}], [checks, {}])["localitati"])

    def test_j_is_separate(self):
        key = ("1", "BZ", "Sat", "Școală")
        row = {**dict(zip(KEYS, key)), "Regiune": "BZ", "Lot test": 1, FLAG: True,
               "Valabile T2": 200, "Abatere GS (pp)": 7, "Eroare absolută (pp)": 7}
        data = compare([row], [{key: {"J": 1}}, {}])
        self.assertFalse(data["suprapuneri"][0]["Control aritmetic"])
        self.assertEqual(data["localitati"][0]["Doar J și depășire"], 1)
