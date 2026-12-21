import unittest

from electoral_audit import NAMES, audit


def sample(turn=1):
    row = dict(a=100, b=24, b1=18, b2=5, b3=1, c=22, d=2, e=100, f=76)
    names = NAMES if turn == 1 else (NAMES[0], NAMES[-1])
    row.update({name + "-voturi": 22 // len(names) for name in names})
    return row


class AuditTests(unittest.TestCase):
    def test_both_rounds(self):
        for turn in (1, 2):
            row = sample(turn)
            data = audit([row, row], list(row), turn)
            self.assertEqual(data["details"], [])
            self.assertEqual(sum(data["totals"].values()), 44)
            self.assertTrue(all(x["Verificate"] == 2 for x in data["summary"]))

    def test_rules(self):
        for field, value, codes in [
            ("a", 17, {"E01"}), ("b3", 0, {"E02"}), ("d", 3, {"E03", "E05"}),
            ("d", 1, {"J"}), ("e", 101, {"R6", "R7"}),
            (NAMES[1] + "-voturi", 4, {"E04"}),
        ]:
            row = sample()
            row[field] = value
            self.assertEqual({x["Cod"] for x in audit([row], row, 1)["details"]}, codes)

    def test_missing_fields(self):
        row = sample()
        del row["b3"], row[NAMES[2] + "-voturi"]
        data = audit([row], row, 1)
        self.assertEqual([x["Cod"] for x in data["summary"] if x["Neverificate"]], ["E02", "E04"])
        self.assertEqual(data["details"], [])

    def test_invalid_vote(self):
        for value in (None, float("nan"), -1, "abc", 1.2, float("inf")):
            row = sample()
            row[NAMES[0] + "-voturi"] = value
            data = audit([row], row, 1)
            self.assertEqual(data["complete"], 0)
            self.assertEqual(data["details"][0]["Cod"], "DATE")

    def test_duplicates(self):
        row = sample()
        row[NAMES[0] + "-voturi.1"] = 2
        data = audit([row], row, 1)
        self.assertTrue(data["unknown"])
        self.assertEqual(data["summary"][3]["Neverificate"], 1)

    def test_header_normalization(self):
        row = sample(2)
        row["Nicusor Daniel Dan-voturi"] = row.pop(NAMES[-1] + "-voturi")
        self.assertEqual(audit([row], row, 2)["absent"], [])


if __name__ == "__main__":
    unittest.main()
