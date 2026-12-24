import hashlib
from itertools import combinations,product
import unittest

import numpy as np
import local
from pack import OUT,pack
from replay import complete
import small
from summary import read


class Exact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cost = small.construction()
        cls.exact = small.representations()
        cls.opts = small.options(cls.exact)

    def test_build(self):
        self.assertEqual(self.cost[small.SINGLE],0)
        self.assertEqual(self.cost[small.FULL],10)
        # One pair is necessary and sufficient to build a standalone triple.
        self.assertEqual(self.cost[1<<8],2)
        self.assertEqual(self.cost[1<<2],1)

    def test_every_basis(self):
        # Direct 3^3 enumeration, independent of the free dictionary DP.
        coeff = np.array(list(product((-1,0,1),repeat=3)))
        for mask in self.opts[:,0]:
            atoms = small.V[(mask & small.BITS)!=0]
            vals = coeff@atoms
            self.assertEqual(len(np.unique(vals,axis=0)),27)
            for i,v in enumerate(small.V):
                ids = np.flatnonzero((vals==v).all(axis=1))
                want = np.count_nonzero(coeff[ids[0]]) if len(ids) else 99
                self.assertEqual(self.exact[mask,i],want)

    def test_optimum(self):
        freq = np.full(13,16,dtype="i4")
        results = list(small.solve(freq,self.exact,self.cost,self.opts))
        self.assertEqual([r[1] for r in results],[224,130,70,25,10])
        self.assertEqual([r[3] for r in results],[224,115,70,25,10])
        opt = min(int(self.cost[a|b])+16*int((np.minimum(
            self.exact[a],self.exact[b])-1).sum()) for a,b in combinations(self.opts[:,0],2))
        self.assertEqual(results[1][1],opt)


class Large(unittest.TestCase):
    def test_local_bases(self):
        with np.load(OUT/"covers.npz") as f:
            for k in range(1,10):
                local.check_cover(k,f[f"k{k}"])
                self.assertEqual(sum(local.widths(k)),128)

    def test_identity(self):
        x = np.eye(128,dtype="i1")
        self.assertEqual(local.measure(x,1),(128,0,128,0,1))

    def test_shared_slots_and_rollback(self):
        pairs = np.array([[1,-2],[3,4]],dtype="i4")
        sel = np.array([[129,3],[130,129],[-5,4]],dtype="i4")
        labels,forms = pack(pairs,sel)
        np.testing.assert_array_equal(labels,[0,1,0])
        self.assertEqual(len(complete(forms[[129,3,5,4]])),124)
        with self.assertRaises(ValueError):
            complete(forms[[129,1,2]])
        with self.assertRaises(ValueError):
            pack(pairs,np.array([[129,-1,2]],dtype="i4"))

    def test_labels(self):
        labels = np.load(OUT/"labels.npy")
        r = read(OUT/"block0.csv")[0]
        self.assertEqual(hashlib.sha256(labels.tobytes()).hexdigest(),r["labels_sha256"])
        self.assertEqual(len(np.unique(labels)),int(r["bases"]))
