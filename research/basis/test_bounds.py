from itertools import product
import unittest
import numpy as np
from bounds import CAPS, support_bounds


class BoundsTest(unittest.TestCase):
    def test_exact_enumeration(self):
        # All ternary rows include the unit vectors. Extra rows break symmetry.
        rng = np.random.default_rng(42)
        for n in (2,3,4):
            w = np.array(list(product((-1,0,1), repeat=n)),dtype="i8")
            w = np.vstack((w,w[rng.integers(len(w),size=len(w)//2)]))
            g = w.T@w
            self.assertGreater(np.linalg.eigvalsh(3*g-len(w)*np.eye(n)).min(),0)
            bounds = support_bounds(len(w),g,abs(w).T@abs(w))
            for k,bound in zip(CAPS,bounds):
                q = np.array(list(product(range(-k,k+1),repeat=n)))
                y = q@w.T
                ok = (abs(y).max(axis=1)<=k)&(q!=0).any(axis=1)
                self.assertLessEqual(bound,np.count_nonzero(y[ok],axis=1).min())
