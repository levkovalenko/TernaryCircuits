from itertools import combinations
import unittest
import numpy as np
from padding import intervals, compile_masks, execute, palette, directions


class TestMasks(unittest.TestCase):
    def test_extremes(self):
        w=np.zeros((48,32),dtype="i1")
        w[0]=1
        w[1]=-1
        w[16:32,0:20]=-1
        w[32:,0:5]=1
        m,n,c=compile_masks(w,*intervals(w))
        self.assertEqual(c.tolist(),[-1,20,16])
        for a in range(-128,128):
            x=np.full(32,a,dtype="i1")
            np.testing.assert_array_equal(execute(m,n,c,x),w@x.astype("i4"))
        self.assertEqual(directions(m,n,32),4)

    def test_palette(self):
        rng=np.random.default_rng(42)
        for _ in range(100):
            lo,hi=np.sort(rng.integers(0,7,(2,10)),axis=0)
            p=palette(lo,hi)
            def hits(q):
                return all(any(a<=z<=b for z in q) for a,b in zip(lo,hi))
            self.assertTrue(hits(p))
            self.assertFalse(any(hits(q) for q in combinations(range(7),len(p)-1)))
