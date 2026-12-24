import itertools
import json
import unittest
from pathlib import Path

import numpy as np

from bonsai import decode
from exact import solve, solve_transposed
from tree import Graph, build, optimize
from verify import pack


def enumerate_trees(n):
    def rec(i, j):
        if j == i + 1:
            yield {}
        for k in range(i + 1, j):
            for left in rec(i, k):
                for right in rec(k, j):
                    yield {(i, j): k, **left, **right}

    yield from rec(0, n)


class SearchTest(unittest.TestCase):
    def test_exact_example(self):
        w = np.array([[1, -1, 0, 1], [1, -1, 1, 0], [-1, 1, 0, 1]])
        self.assertEqual(solve(w)[0].size, 4)

    def test_exhaustive_two_by_three(self):
        for flat in itertools.product((-1, 0, 1), repeat=6):
            w = np.array(flat).reshape(2, 3)
            self.assertEqual(solve(w)[0].size, solve_transposed(w)[0].size)

    def test_zero_and_opposites(self):
        w = np.array([[0, 0, 0], [-1, 0, 0], [1, 1, 0], [-1, -1, 0]])
        self.assertEqual(solve(w)[0].size, 1)
        self.assertEqual(solve_transposed(w)[0].size, 1)

    def test_budget(self):
        with self.assertRaises(TimeoutError):
            solve(np.array([[1, -1, 1], [1, 1, 1]]), max_states=0)

    def test_all_trees(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            w = rng.integers(-1, 2, (7, 6))
            cost, split = optimize(w)
            self.assertEqual(
                cost[0, -1], min(build(w, t).size for t in enumerate_trees(6))
            )
            self.assertEqual(cost[0, -1], build(w, split).size)

    def test_rank_compression(self):
        rng = np.random.default_rng(7)
        w = rng.integers(-1, 2, (40, 128), dtype=np.int8)
        w[:, 9:30] = 0
        w = np.vstack([w, -w, np.zeros_like(w)])
        cost, s = optimize(w)
        g = build(w, s)
        self.assertEqual(cost[0, -1], g.size)
        np.testing.assert_array_equal(g.evaluate(np.eye(128, dtype=int)), w)

    def test_exact_records(self):
        for case in json.loads(Path("results/exact.json").read_text()):
            w = np.array(case["weights"])
            g = Graph(
                5, [np.array([op]) for op in case["ops"]], np.array(case["outputs"])
            )
            np.testing.assert_array_equal(g.evaluate(np.eye(5, dtype=int)), w)
            self.assertEqual(g.size, case["minimum"])
            opt, log = solve_transposed(w)
            self.assertEqual(opt.size, g.size)
            self.assertEqual(log, case["transpose_search"])

    def test_pack(self):
        rng = np.random.default_rng(3)
        w = rng.integers(-1, 2, (100, 128))
        scales = rng.random(100).astype(np.float16)
        actual, s = decode(pack(w, scales))
        np.testing.assert_array_equal(w, actual)
        np.testing.assert_array_equal(scales, s)

    @unittest.skipUnless(Path("pairs.so").exists(), "Build pairs.so for C++ test")
    def test_pairs(self):
        from flexible import flexible

        rng = np.random.default_rng(123)
        w = rng.integers(-1, 2, (500, 128), dtype=np.int8)
        w = np.vstack([w, -w, np.zeros_like(w)])
        g, _, pairs = flexible(w, 16)
        self.assertGreater(pairs, 0)
        np.testing.assert_array_equal(g.evaluate(np.eye(128, dtype=int)), w)


if __name__ == "__main__":
    unittest.main()
