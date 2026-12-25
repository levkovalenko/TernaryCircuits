from unittest import TestCase
from analyze import HERE, layout, passes, read, summarize


class SweepTest(TestCase):
    def test_padding_and_singleton(self):
        self.assertEqual(passes("b32F", 1), 1)
        self.assertEqual(passes("b32F", 104), 11)
        self.assertEqual(passes("pad2", 104), 4)
        self.assertEqual(passes("rev4", 104), 1)
        self.assertEqual(passes("b32F", 128), 4)

    def test_traffic(self):
        _, w, tail = layout()
        self.assertEqual(tail, 360652800)
        self.assertEqual(w[128]*7 + w[104], 98533785600)
        self.assertEqual(w[1]*8, 47996928000)

    def test_reject_duplicate_and_missing(self):
        raw = read(HERE / "out/sweep.csv")
        shapes, _, _ = layout()
        for rows in (raw[:-1], raw+[raw[0]]):
            with self.assertRaises(AssertionError):
                summarize(rows, shapes)
