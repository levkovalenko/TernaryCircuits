"""Brute-force check of the upper-bound calculation on small matrices."""
from collections import Counter
import itertools
import unittest

import numpy as np

from probe_wide import probe
from test_dictionary import initial, WIDTHS


def exhaustive(w,d):
    # At most five one-coordinate chunks per row, thus no depth constraint
    # binds. Iterate every set of d-1 donors including possible slot collisions.
    v = w[:,::8]
    keys = set()
    for r,row in enumerate(v):
        for j in np.flatnonzero(row):
            avail = set(np.flatnonzero(row)) - {j}
            for cols in itertools.combinations(avail,d-1):
                matches = [[t for t,other in enumerate(v) if t!=r and other[k]
                            and other[k]*row[k]*other[j]==-row[j]] for k in cols]
                if all(matches):
                    for i in avail-set(cols):
                        keys.add((j,i,int(row[i]*row[j]),r))
    counts = Counter(k[:3] for k in keys)
    gains = Counter()
    for (j,_,_),freq in counts.items():
        gains[j]+=freq-1
    return (len(keys),len(counts),sum(v>1 for v in counts.values()),
            sum(gains.values()),sum(max(0,v-2) for v in gains.values()))


class WideTest(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(73)
        for _ in range(10):
            w=np.zeros((8,128),dtype="i1")
            w[:,:40:8]=rng.integers(-1,2,(8,5),dtype="i1")
            w[:,0]=1
            counts=probe(w,WIDTHS,initial(w))
            for d in (3,4):
                np.testing.assert_array_equal(counts[d-3],exhaustive(w,d))
