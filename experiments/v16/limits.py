"""Bounds for a fixed dictionary and for independent random controls."""
import ctypes as ct
from functools import lru_cache
from math import log2, log, lgamma
from pathlib import Path
import numpy as np


def projections(w, layers, perm, widths):
    # A balanced ternary tag for each segment. Cancellations may leave an
    # overestimate of support. False matches only weaken the certificate.
    n = len(widths)
    assert sum(widths) == 128 and max(widths) <= 8 and n <= 24
    assert np.array_equal(np.sort(perm), np.arange(128)) and len(layers) <= 8
    assert np.all((w >= -1) & (w <= 1)) and w.dtype.kind == "i"
    seg = np.empty(128, dtype="i4")
    seg[perm] = np.repeat(np.arange(n), widths)
    tags = np.zeros((129 + sum(map(len, layers)), n), dtype="i4")
    tags[1+perm, seg[perm]] = np.concatenate([3**np.arange(d) for d in widths])
    support = np.zeros(len(tags), dtype="i4")
    support[1:129] = 1 << seg
    offset = 129
    for level in layers:
        a, b = level.T
        assert np.all((abs(level) < offset) & (level != 0))
        dst = slice(offset, offset+len(a))
        support[dst] = support[abs(a)] | support[abs(b)]
        tags[dst] = (tags[abs(a)] * np.sign(a)[:, None] +
                     tags[abs(b)] * np.sign(b)[:, None])
        offset += len(a)
    return tags[129:], support[129:], w @ tags[1:129]


def fixed_terms(tags, support, target):
    lib = ct.CDLL(str(Path(__file__).with_name("credits.so")))
    ptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.terms.argtypes = [ct.c_int]*3 + [ptr]*4
    lib.terms.restype = ct.c_int64
    out = np.empty(len(target), dtype="i4")
    assert tags.shape == (len(support), target.shape[1])
    total = lib.terms(target.shape[1], len(tags), len(target), tags, support, target, out)
    assert total >= 0 and total == out.sum()
    return out


def distinct_bound(w):
    # First output needs a connected binary subgraph, then a new gate
    # per other distinct nontrivial output, ignoring its sign.
    sign = w[np.arange(len(w)), (w != 0).argmax(axis=1)]
    widths = np.count_nonzero(w, axis=1)
    rows = (w*sign[:, None])[widths >= 2]
    distinct = len(np.unique(np.ascontiguousarray(rows).view("V128")))
    return distinct, int(widths.min()), distinct+int(widths[widths >= 2].min())-2


def logfact(n):
    return lgamma(n+1)/log(2)


def populations(w):
    counts = np.stack([(w == x).sum(axis=1) for x in (-1, 0, 1)])
    f = np.array([logfact(i) for i in range(129)])
    return w.size*log2(3), len(w)*f[128]-float(f[counts].sum())


def local_tree(codes, width):
    """Split every requested pattern into halves, memoizing by position and sign orbit."""
    codes = np.unique(abs(codes))
    if width == 1:
        return 0
    base = 3**(width//2)
    high = (codes+base//2)//base
    low = codes-base*high
    gates = np.count_nonzero((low != 0) & (high != 0))
    return (gates + local_tree(low, width//2) +
            local_tree(high, width-width//2))


def whole_segments(target, widths):
    """Sandwich the optimal cost of joining whole, disjoint segments."""
    local = built = repeats = reused = 0
    available = target != 0
    for j, (x, width) in enumerate(zip(target.T, widths, strict=True)):
        codes = np.unique(abs(x))
        local += np.count_nonzero(~np.isin(codes, np.r_[0, 3**np.arange(width)]))
        built += local_tree(codes, width)
        for i, y in enumerate(target.T[:j]):
            live = np.flatnonzero((x != 0) & (y != 0))
            # Signed pair, modulo one COMMON sign. Range of y is [-3280,3280].
            pair = abs(6561*x[live] + y[live])
            order = np.argsort(pair)
            equal = np.diff(pair[order]) == 0
            repeats += np.count_nonzero(equal)
            if not equal.any():
                continue
            idx = order[np.r_[False, equal] | np.r_[equal, False]]
            cand = live[idx]
            free = available[cand, i] & available[cand, j]
            hits = np.diff(pair[idx[free]]) == 0
            if hits.any():
                used = cand[free][np.r_[False, hits] | np.r_[hits, False]]
                available[used, i] = available[used, j] = False
                reused += np.count_nonzero(hits)
    independent = np.maximum(0, np.count_nonzero(target, axis=1)-1).sum()
    assert built >= local and reused <= repeats
    return int(local), int(independent), repeats, built, reused


def count_table(m, upper):
    """Prefix bound for all sizes at once, including reachability."""
    s = np.arange(upper+1)
    fact = np.r_[0., np.log2(np.arange(1, 2*upper+m+1)).cumsum()]
    n = 128+s
    last = s-np.where(s >= 512, s//4, 0)
    # A signed pair is encoded by two ordered labels. Replace the optional
    # zero output by a dummy label to upper bound reachable assignments.
    length = 2*last+m
    x = 1.25
    cover = (fact[length] + last*log2(np.expm1(x)) +
             (n+1-last)*x/log(2)-length*np.log2(x*(n+1)))
    # All slots in the last block and at outputs may choose one of n+1
    # labels. The m outputs also use one sign bit each.
    bits = length*np.log2(n+1)+m-fact[last]+np.minimum(cover, 0)
    prefix = s-last
    while prefix.max() > 0:
        prev = np.where(prefix >= 512, prefix//4, 0)
        size = prefix-prev
        bits += 2*size*np.log2(128+prefix)-fact[size]
        prefix = prev
    return np.maximum.accumulate(bits)+np.log2(s+1)


@lru_cache(maxsize=2)
def control_curve(m):
    return count_table(m, 12*m)


def typical(bits, m):
    curve = control_curve(m)
    first = int(np.searchsorted(curve, bits-81, side="right"))
    assert 0 < first < len(curve)
    return first
