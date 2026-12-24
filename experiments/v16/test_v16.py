import itertools
from math import comb, factorial, expm1, exp
import unittest
import numpy as np

from codec import archive, decode, measure
from limits import count_table, fixed_terms, whole_segments, local_tree, projections


class Bounds(unittest.TestCase):
    def test_credit_against_all_short_sums(self):
        # Exhaustive signed sums, including repeated dictionary terms,
        # cancellation, zero coordinates and a false positive support bit.
        atoms = np.array([[1, 1, 0, 0], [1, 1, -1, 0],
                          [1, -1, 1, -1], [2, 0, 0, 1]], "i4")
        masks = np.array([3, 7, 15, 11], "i4")
        bank = np.vstack([np.eye(4, dtype="i4"), atoms])
        signed = np.vstack([bank, -bank])
        for length in range(1, 5):
            idx = list(itertools.combinations_with_replacement(range(len(signed)), length))
            w = signed[idx].sum(1, dtype="i4")
            lower = fixed_terms(atoms, masks, w)
            self.assertTrue((lower <= length).all())
            # Independent, dense implementation of the pricing rule.
            active = (masks[:, None] >> np.arange(4)) & 1
            q = ((abs(w[:, None]) == abs(atoms)) & (w[:, None] != 0) & (active == 1)).sum(2)
            cap = 1680 // np.maximum(3, q+active.sum(1))
            p = np.where(active, cap[:, :, None], 840).min(1)
            np.testing.assert_array_equal(lower, ((p*(w != 0)).sum(1)+839)//840)

    def test_permutation_and_collisions(self):
        w = np.zeros((1, 128), "i1")
        w[0, :3] = [1, -1, 1]
        perm = np.arange(128)[::-1]
        layers = [np.array([[1, -2], [1, 1]], "i4"), np.array([[129, 3]], "i4")]
        tags, masks, target = projections(w, layers, perm, [8]*16)
        np.testing.assert_array_equal(tags[-1], target[0])
        self.assertEqual(list(masks), [1 << 15]*3)
        self.assertEqual(fixed_terms(tags, masks, target)[0], 1)

    def test_whole_segments(self):
        for width in range(1, 9):
            count = (3**width-1)//2
            self.assertEqual(local_tree(np.arange(count+1), width), count-width)
        w = np.array([[1, 1, 1], [-1, -1, 0], [1, -1, -1]], "i4")
        # Each pair occurs twice up to sign, but row zero cannot use both.
        self.assertEqual(whole_segments(w, [1]*3), (0, 5, 2, 0, 1))

    def test_occupancy(self):
        # Exact count by inclusion-exclusion compared with coefficient bound.
        for b in range(1, 7):
            n, m = b+129, 3
            length = 2*b+m
            exact = sum((-1)**i*comb(b,i)*(n-i)**length for i in range(b+1))
            upper = factorial(length)*expm1(1.25)**b*exp((n-b)*1.25)/1.25**length
            self.assertLessEqual(exact, upper)
            self.assertGreaterEqual(2**count_table(m, b)[-1], exact*2**m/factorial(b))


class Codec(unittest.TestCase):
    def test_runs_and_holes(self):
        layers = [np.array([[1, -4], [1, -2], [1, 2], [3, 4], [5, -8]], "i4")]
        dest = np.array([[129, 0, -131], [-3, 133, 2], [0, 0, 1]], "i4")
        self.assertEqual(measure(layers, dest)["runs"], 3)

    def test_v15_public_examples(self):
        from study import OLD15, lower
        from product import read_product
        from replay import execute
        for height in (7, 8):
            layers, dest = lower(read_product(OLD15/"out"/f"down-h{height}.npz"))
            restored, output = decode(archive(layers, dest, b"run1"))
            basis = np.eye(128, dtype="i4")
            np.testing.assert_array_equal(execute(layers, dest, basis),
                                          execute(restored, output, basis))


if __name__ == "__main__":
    unittest.main()
