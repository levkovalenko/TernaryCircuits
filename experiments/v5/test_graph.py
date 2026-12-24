import unittest
from itertools import product

import numpy as np

from circuit import synthesize
from depth import measure, optimal_splits, optimal_widths
from down import synth
from prepare import group, tensors
from solve import optimal


class TestGraph(unittest.TestCase):
    def test_conflicts(self):
        items = [
            (0, 1, (0, 1, 2)),
            (0, 1, (0, 1)),
            (0, 3, (2, 3, 4)),
            (1, 2, (2, 3)),
            (3, 5, (2, 5)),
            (4, 5, (4, 6)),
        ]

        def brute(bits):
            used = []
            cost = 0
            for take, (a, b, rows) in zip(bits, items):
                if take:
                    cost += len(rows) - 1
                    used.extend((r, j) for r in rows for j in (a, b))
            return cost if len(used) == len(set(used)) else -1

        chosen, _ = optimal(items)
        self.assertEqual(
            sum(len(rows) - 1 for _, _, rows in chosen),
            max(map(brute, product([0, 1], repeat=len(items)))),
        )

    def test_zero_and_sign(self):
        w = np.zeros((4, 128), dtype="i1")
        w[0, [0, 9, 16, 24]] = [-1, 1, -1, 1]
        w[1] = -w[0]
        w[1, 16] = 0
        w[2, 17] = -1
        plan = np.array([[0, 0, 1, 0], [0, 0, 1, 1]], dtype="u2")
        dag = synthesize(w, plan)
        np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i2"))[:, 0], w)

    def test_splits(self):
        widths = optimal_widths()[1]
        self.assertEqual(widths, (6,) * 5 + (7,) * 14)
        w = np.ones((1, 128), dtype="i1")
        self.assertEqual(optimal_splits(widths), measure(w, widths)[3])
        dag = synth(w, widths)
        self.assertEqual(dag.depths()[0], 7)
        np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i2")), w)

    def test_separate_scales(self):
        w = group(tensors(), 0)
        x = np.random.default_rng(42).integers(-127, 128, (128, 2), dtype="i4")
        z = x * np.repeat([1, 17, 5, 11], 32).astype("i4")[:, None]
        for mode in ("all", "q32"):
            dag = synthesize(w, np.load(f"plans/{mode}-00.npy"), mode == "q32")
            np.testing.assert_array_equal(dag.evaluate(z).sum(1), w.astype("i4") @ z)


if __name__ == "__main__":
    unittest.main()
