from itertools import product
import unittest
import numpy as np
from exact import Space,minimize
from experiment import bound,cost,grow,local_order
from catalog import build
from hybrid import schedule,evaluate
from replay import stream,verify


class HierarchyTest(unittest.TestCase):
    def test_exact_three(self):
        class Fixture(Space):
            def samples(self):
                yield "uniform",[16]*13
        rows=list(minimize(Fixture(3),4))
        self.assertEqual([(r[-2],r[-1]) for r in rows],[(i,i) for i in [224,177,130,115,100]])

    def test_all_first_changes(self):
        s=Space(4)
        self.assertEqual(len(s.children(s.root)),24)
        for basis in s.children(s.root):
            self.assertEqual(round(abs(np.linalg.det([s.v[i] for i in basis]))),1)

    def test_catalog(self):
        for k in range(1,9):
            forms,parent,split,demand=build(k)
            self.assertEqual(len(forms),(3**k+1)//2)
            self.assertTrue(np.all(demand[:,0]>=demand[:,1]))
            for i,(p,u) in enumerate(parent):
                if not p:
                    continue
                pivot=np.flatnonzero(forms[p])[-1]
                self.assertEqual(pivot,np.flatnonzero(forms[i])[-1])
                self.assertEqual(forms[p,np.flatnonzero(forms[abs(u)])[0]],0)

    def test_hybrid(self):
        for k,size in [(6,26),(7,58),(8,88)]:
            plan=schedule(k)
            self.assertEqual(len(plan[2]),size)
            evaluate(k,plan)

    def test_stream(self):
        rng=np.random.default_rng(44)
        w=rng.integers(-1,2,(103,128),dtype="i1")
        x=rng.integers(-128,128,(128,7),dtype="i4")
        y,built,added,stack=stream(w,x,[4]*32)
        np.testing.assert_array_equal(y,w@x)
        self.assertEqual(built,32*36)
        self.assertEqual(stack,3)
        self.assertEqual(added,np.count_nonzero(w.reshape(-1,4).any(axis=1))-len(w))

    def test_cpp_against_exhaustive_greedy(self):
        # Independent direct rescoring of every candidate edge on a small matrix.
        rng=np.random.default_rng(42)
        w=np.zeros((160,128),dtype="i1")
        w[:,:10]=rng.integers(-1,2,(160,10))
        for star in (True,False):
            log=grow(w,star,12)
            states=[(w,set())]
            best=np.count_nonzero(w,axis=1)
            for step,(parent,t,gain,d) in enumerate(log):
                candidates=[]
                for p,(x,used) in enumerate(states[:1] if star else states):
                    for act in range(10):
                        if act//2 in used:
                            continue
                        y=x.copy()
                        i=2*(act//2)
                        y[:,i+1]-=(1-2*(act%2))*y[:,i]
                        val=np.where(abs(y).max(axis=1)<=1,np.count_nonzero(y,axis=1),999)
                        score=int(np.maximum(0,best-val).sum())
                        candidates.append((score,p,act,y,val))
                score,p,act,y,val=max(candidates,key=lambda c:c[0])
                self.assertEqual((score,p,act),(gain,parent,t))
                states.append((y,states[p][1]|{act//2}))
                best=np.minimum(best,val)
            self.assertEqual(verify(w,log,star),cost(np.count_nonzero(w)-len(w),log,12))

    def test_bounds_and_invalid_input(self):
        w=np.zeros((81,128),dtype="i1")
        w[:,:4]=list(product((-1,0,1),repeat=4))
        w[:,7]=1
        log=grow(w)
        _,saving=local_order(w)
        naive=np.count_nonzero(w)-len(w)
        for e in range(129):
            self.assertLessEqual(max(bound(w,e),naive-saving[e]),cost(naive,log,e))
        with self.assertRaises(ValueError):
            grow(w[:,:20])
        w[0,0]=2
        with self.assertRaises(ValueError):
            grow(w)


if __name__=="__main__":
    unittest.main()
