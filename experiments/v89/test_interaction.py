import unittest
from analyze import analyze, contrast


class FactorialTest(unittest.TestCase):
    def test_additive_and_opposing_savings(self):
        self.assertEqual(contrast(10, 7, 8, 5), (3, 2, 5, 0))
        self.assertEqual(contrast(10, 7, 8, 6), (3, 2, 4, -1))
        self.assertEqual(contrast(10, 7, 8, 4), (3, 2, 6, 1))

    def test_shared_prefill_cancels(self):
        a, b, joint, extra = contrast(6, 7, 4, 5)
        self.assertEqual(contrast(106, 57, 104, 55), (a+50, b, joint+50, extra))

    def test_replays_are_not_prefill_measurements(self):
        pairs, rates = analyze()
        for clock in ("wall", "busy"):
            rows = [r for r in pairs if r["clock"] == clock]
            self.assertEqual(len(rows), 14)
            self.assertEqual(sum(r["total_AB_s"] != "" for r in rows), 8)
            self.assertEqual(sum(r["clock"] == clock for r in rates), 50)
            for r in rows:
                self.assertEqual(r["excess_s"], r["gen_B_after_A_s"] - r["gen_B_s"])
