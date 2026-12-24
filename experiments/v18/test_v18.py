import unittest
import itertools
import numpy as np
from boolean import check
from geometry import costs
from plans import balanced, entries, operations, plan
from verify import half_table, verify


class Structure(unittest.TestCase):
    def test_signed_hamming(self):
        rng=np.random.default_rng(42)
        w=rng.integers(-1,2,(101,32),dtype="i1")
        w[:3]=0
        w[1,0]=1
        w[2]=-w[1]
        w[3]=-w[4]
        w[5]=w[6]
        w[7]=1
        expected=[]
        for i,x in enumerate(w):
            direct=max(0,np.count_nonzero(x)-1)
            near=min(np.count_nonzero(x!=sign*y) for j,y in enumerate(w)
                     for sign in (-1,1) if i!=j)
            expected.append(min(direct,near))
        np.testing.assert_array_equal(costs(w),expected)
        np.testing.assert_array_equal(costs(w[7:8]),[31])

    def test_boolean_extremes(self):
        w=np.repeat(np.array([-1,0,1],"i1")[:,None],128,axis=1)
        for start in [-128,0]:
            check(w,np.arange(start,start+128,dtype="i1"))
        for q in (-128,-1,0,1,127):
            check(w,np.full(128,q,"i1"))

    def test_all_ternary_directions(self):
        for k in range(5,9):
            x=np.array([-128,127,-64,63,-7,4,0,13],"i2")[:k]
            w=np.array(list(itertools.product([-1,0,1],repeat=k)),"i2")
            t=w @ (3**np.arange(k))
            y=np.sign(t)*half_table(x)[abs(t)]
            np.testing.assert_array_equal(y,w@x)

    def test_pack_and_interpret(self):
        rng=np.random.default_rng(0)
        w=rng.integers(-1,2,(97,128),dtype="i1")
        w[:3]=np.array([-1,0,1])[:,None]
        x=np.tile(np.array([127,-128],"i2"),64)
        for m in (1024,5120,17408):
            verify(w,x,plan(m,False))
        check(w,x.astype("i1"))

    def test_balance(self):
        for s in range(4,32):
            p=balanced(s)
            self.assertEqual(sum(p),32)
            self.assertLessEqual(max(p)-min(p),1)
            self.assertEqual(operations(5120,p),4*(entries(p)-s-32)+5120*(4*s-1))


if __name__=="__main__":
    unittest.main()
