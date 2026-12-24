import unittest
import numpy as np
from order import discard, intervals, partition_order


class SchedulingTests(unittest.TestCase):
    def test_inclusive_lifetimes_and_sites(self):
        rows = np.array([0,0,1,2,2,3])
        ids = np.array([5,6,6,5,7,5])
        peak,mandatory,gaps,sites = intervals(4,rows,ids,np.arange(4))
        self.assertEqual(peak,2)
        np.testing.assert_array_equal(mandatory,[2,1,2,1])
        np.testing.assert_array_equal(gaps,[[1,1]])
        np.testing.assert_array_equal(sites,[3])
        peak,mandatory,gaps,sites = intervals(4,rows,ids,np.array([0,3,2,1]))
        np.testing.assert_array_equal(gaps,[[1,2]])
        np.testing.assert_array_equal(sites,[2])
        self.assertEqual(peak,3)
        self.assertEqual(discard(mandatory,gaps,2)[1],2)

    def test_empty(self):
        empty = np.array([],dtype="i4")
        order = partition_order(4,empty,empty)
        peak,mandatory,gaps,sites = intervals(4,empty,empty,order)
        self.assertEqual((peak,len(sites),discard(mandatory,gaps,0)[1]),(0,0,0))

    def test_bounds(self):
        mandatory = np.array([1,2,1],dtype="i4")
        for cap,gaps in [(1,[]),(3,[[0,3]]),(4,[[1,1],[0,2]])]:
            with self.assertRaises(ValueError):
                discard(mandatory,np.array(gaps,dtype="i4").reshape(-1,2),cap)

    def test_against_exhaustive_subsets(self):
        rng = np.random.default_rng(42)
        for _ in range(160):
            m = int(rng.integers(1,10))
            n = int(rng.integers(1,11))
            mandatory = rng.integers(0,4,m,dtype="i4")
            limit = int(mandatory.max()+rng.integers(0,4))
            gaps = np.sort(rng.integers(0,m,(n,2),dtype="i4"),axis=1)
            gaps = gaps[gaps[:,0].argsort()]
            t = np.arange(m)
            load = (gaps[:,0,None]<=t) & (t<=gaps[:,1,None])
            masks = (np.arange(1<<n)[:,None]>>np.arange(n))&1
            feasible = np.all(masks@load+mandatory<=limit,axis=1)
            optimum = masks[feasible].sum(axis=1).max()
            drop,peak = discard(mandatory,gaps,limit)
            self.assertEqual(n-drop.sum(),optimum)
            self.assertEqual(peak,(load[~drop].sum(axis=0)+mandatory).max())
