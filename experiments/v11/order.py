"""One row permutation per independent 128-input group. Only temporary pairs move."""
import ctypes as ct
from functools import lru_cache

import numpy as np


@lru_cache
def metis():
    lib = ct.CDLL("libmetis.so.5")
    # Standard Linux METIS 5 ABI, with 32-bit idx_t.
    buf = np.zeros(80, dtype="i4")
    code = lib.METIS_SetDefaultOptions(ct.c_void_p(buf.ctypes.data))
    if code != 1 or not np.all(buf[:40] == -1) or np.any(buf[40:]):
        raise RuntimeError("Need METIS 5 with 32-bit idx_t")
    lib.METIS_PartGraphRecursive.argtypes = [ct.c_void_p]*13
    return lib


def partition_order(m, rows, ids):
    # Each hyperedge is a star. Summing duplicate links makes their weight explicit.
    p = np.argsort(ids,kind="stable")
    adjacent = ids[p][1:] == ids[p][:-1]
    if not adjacent.any():
        return np.arange(m,dtype="i4")
    seq = rows[p]
    roots = np.maximum.accumulate(np.where(np.r_[True,~adjacent],np.arange(len(p)),0))
    a,b = seq[roots[1:][adjacent]],seq[1:][adjacent]
    keys, count = np.unique(np.r_[a,b].astype("i8")*m+np.r_[b,a],return_counts=True)
    offsets = np.r_[0,np.cumsum(np.bincount(keys//m,minlength=m))].astype("i4")
    cols = (keys%m).astype("i4")
    weights = count.astype("i4")
    parts = np.empty(m,dtype="i4")
    options = np.full(40,-1,dtype="i4")
    options[8] = 42  # METIS_OPTION_SEED
    size, constraints, cut = ct.c_int(m),ct.c_int(1),ct.c_int()
    k = ct.c_int(max(2, 1 << max(0, m.bit_length()-7)))
    status = metis().METIS_PartGraphRecursive(
        ct.byref(size),ct.byref(constraints),offsets.ctypes.data,cols.ctypes.data,
        None,None,weights.ctypes.data,ct.byref(k),None,None,options.ctypes.data,
        ct.byref(cut),parts.ctypes.data)
    if status != 1:
        raise RuntimeError(f"METIS returned {status}")
    return np.argsort(parts,kind="stable").astype("i4")


def uses(data, dictionary, paid):
    a = data["selector"]
    lo = 129+dictionary
    residual = int(data["residual"])
    rows, slots = np.nonzero(np.abs(a)>=lo)
    ids = np.abs(a[rows,slots])
    assert not np.any((ids>=residual)&(ids<residual+paid))
    return len(a),rows.astype("i4"),ids


def intervals(m,rows,ids,order):
    assert np.array_equal(np.sort(order),np.arange(m))
    if not len(ids):
        return 0, np.zeros(m,dtype="i4"), np.empty((0,2),dtype="i4"), np.empty(0,dtype="i8")
    pos = np.empty(m,dtype="i4")
    pos[order] = np.arange(m)
    row = pos[rows]
    sort = np.lexsort((row,ids))
    same = ids[sort][1:] == ids[sort][:-1]
    seq = row[sort]
    assert np.all(np.diff(seq)[same]>0)
    starts = seq[np.r_[True,~same]]
    ends = seq[np.r_[~same,True]]
    live = np.bincount(starts,minlength=m+1)-np.bincount(ends+1,minlength=m+1)
    peak = int(np.cumsum(live).max())
    # A value MUST be present at every row using it. Only interior gaps can be dropped.
    left = seq[:-1][same]+1
    right = seq[1:][same]-1
    keep = left <= right
    idx = np.argsort(left[keep],kind="stable")
    gaps = np.column_stack((left[keep][idx],right[keep][idx])).astype("i4")
    return peak, np.bincount(row,minlength=m).astype("i4"),gaps,sort[1:][same][keep][idx]


@lru_cache
def gap_solver():
    from pathlib import Path
    f = ct.CDLL(str(Path(__file__).with_name("gaps.so"))).evict
    i32 = np.ctypeslib.ndpointer(dtype="i4",flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype="u1",flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int,i32,ct.c_int,i32,ct.c_int,u8]
    f.restype = ct.c_int
    return f


def discard(mandatory,gaps,limit):
    if gaps.shape != (len(gaps),2) or mandatory.ndim != 1:
        raise ValueError("Invalid gap data")
    drops = np.zeros(len(gaps),dtype="u1")
    n = gap_solver()(len(mandatory), mandatory, len(gaps), gaps, limit, drops)
    if n < 0:
        raise ValueError("Budget below mandatory load or invalid gaps")
    assert n == drops.sum()
    kept = gaps[drops==0]
    starts = np.bincount(kept[:,0],minlength=len(mandatory)+1)
    ends = np.bincount(kept[:,1]+1,minlength=len(mandatory)+1)
    peak = int((mandatory+np.cumsum(starts-ends)[:-1]).max())
    assert peak <= limit
    return drops.astype(bool), peak
