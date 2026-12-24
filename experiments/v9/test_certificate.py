import itertools
import unittest

import numpy as np

from certificate import determinants, energy, gcd_witness, gram, margin
from check import determinant


class RigidityTest(unittest.TestCase):
    def test_pivot_and_dependent_prefix(self):
        for w in (np.array([[0,1],[1,1],[1,0]]),
                  np.array([[0,0],[1,0],[0,1]]),
                  np.array([[0,0,1],[0,1,1],[1,0,1],[1,1,0]])):
            w = w.astype("i1")
            n = w.shape[1]
            expected = [determinant(w[[*range(n-1), i]]) for i in range(n-1,len(w))]
            self.assertEqual(determinants(w), expected)

    def test_random_minors(self):
        rng = np.random.default_rng(42)
        for n in (2,3,7,12):
            for _ in range(10):
                w = rng.integers(-1,2,(n+8,n),dtype="i1")
                self.assertEqual(determinants(w), [
                    determinant(w[[*range(n-1), i]]) for i in range(n-1, n+8)])
                np.testing.assert_array_equal(gram(w), w.astype("i8").T @ w.astype("i8"))

    def test_saturated(self):
        w = np.array([[1,0],[0,1],[1,1],[1,-1]],dtype="i1")
        self.assertEqual(gcd_witness(w)[0], 1)
        bound, pair = energy(w)
        self.assertGreater(bound, 0)
        self.assertGreater(pair, len(w))
        for x in itertools.product(range(-3,4), repeat=2):
            self.assertEqual(bool(np.all(np.abs(w @ x) <= 1)), sum(map(abs,x)) <= 1)

    def test_fractional_counterexample(self):
        # Without the gcd condition a half-integral change can be ternary.
        w = np.array([[1,1],[1,-1]],dtype="i1")
        self.assertEqual(gcd_witness(w)[0], 2)
        np.testing.assert_array_equal(w @ (w/2), np.eye(2))

    def test_pair_obstruction(self):
        w = np.eye(2,dtype="i1")
        self.assertEqual(energy(w)[1], len(w))
        np.testing.assert_array_equal(w @ np.ones(2), [1,1])

    def test_reject_overflow_and_singular_proposal(self):
        h = np.eye(2,dtype="i8")
        with self.assertRaises(OverflowError):
            margin(h, h*2**40)
        self.assertLessEqual(margin(h, h*0), 0)
