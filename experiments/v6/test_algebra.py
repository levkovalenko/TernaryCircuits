import unittest
from pathlib import Path

import numpy as np

from discover import problem, solve
from distance import nearby
from pluscheck import plus
from prepare import tensors
from synth import make, synth


class TestAlgebra(unittest.TestCase):
    def setUp(self):
        # A=x0, B=x8+x9, C=x16. The donors contain +/-x10.
        w = np.zeros((3, 128), dtype="i1")
        w[0, [0, 8, 9, 16]] = 1
        w[1, [0, 8, 10]] = 1
        w[2, [16, 9]] = 1
        w[2, 10] = -1
        self.w = w
        self.pairs = np.empty((0, 4), dtype="i4")
        self.empty = np.empty((0, 6), dtype="i4")
        self.edges = np.array([[0, 0, 1, 2, 1, 2]], dtype="i4")

    def test_saving(self):
        for a, b in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            w = self.w * np.array([1, a, b], dtype="i1")[:, None]
            base = synth(w, (8,) * 16, self.pairs, self.empty)
            new = synth(w, (8,) * 16, self.pairs, self.edges)
            np.testing.assert_array_equal(new.evaluate(np.eye(128, dtype="i2")), w)
            self.assertEqual(base.next - new.next, 1)
            self.assertEqual(new.cancellations, 1)

    def test_conflicts(self):
        with self.assertRaises(AssertionError):
            synth(self.w, (8,) * 16, self.pairs, np.repeat(self.edges, 2, axis=0))
        with self.assertRaises(AssertionError):
            synth(self.w, (8,) * 16, self.pairs, self.edges, require_disjoint=True)

    def test_one_flip(self):
        v = np.ones((2, 128), dtype="i1")
        v[0, 3] = -1
        self.assertEqual(nearby(v), 3)

    @unittest.skipUnless(
        Path("search.so").exists(), "build search.so to test candidate generation"
    )
    def test_detection(self):
        edges, control, stats = solve(self.w, (8,) * 16, self.pairs)
        self.assertEqual((len(edges), len(control)), (1, 0))
        dag = synth(self.w, (8,) * 16, self.pairs, edges)
        np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i2")), self.w)

    def test_real(self):
        t = tensors()
        rng = np.random.default_rng(42)
        x = rng.integers(-127, 128, (128, 3), dtype="i4")
        for pair in (True, False):
            data = problem(t, pair, 0)
            for mode in ("edges", "control"):
                dag = make(data, "pair", 0, mode) if pair else plus(*data[:2], 0, mode)
                self.assertEqual(dag.depths().max(), 7)
                np.testing.assert_array_equal(dag.evaluate(x), data[0].astype("i4") @ x)


if __name__ == "__main__":
    unittest.main()
