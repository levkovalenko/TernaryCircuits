"""Split v7 synthesis at the dictionary boundary to extend the selected v8 graph."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v6"))

import numpy as np

from discover import chunks
from v5.circuit import Circuit


def prefix(w, p, pairs, edges, limit=7, require_disjoint=False):
    if limit not in (7, 8):
        raise ValueError("Supported depth limits are 7 and 8")
    m = len(w)
    width = len(p)
    u = np.zeros((m, width, 8), dtype="i4")
    offset = 0
    for j, k in enumerate(p):
        u[:, j, :k] = w[:, offset : offset + k] * np.arange(
            offset + 1, offset + k + 1, dtype="i4"
        )
        offset += k
    assert offset == 128
    u = np.take_along_axis(u, (u == 0).argsort(axis=2, kind="stable"), axis=2)
    sizes = np.count_nonzero(u, axis=2)
    caps = np.array([0, 1, 2, 4, 4, 8, 8, 8, 8])
    excess = caps[sizes].sum(1) - 2**limit
    extra = []
    maxnew = 0
    for r in np.flatnonzero(excess > 0):
        more = []
        for t, gain in ((5, 3), (6, 2), (3, 1), (7, 1)):
            for j in np.flatnonzero(sizes[r] == t):
                if excess[r] <= 0:
                    break
                cut = 2 if t == 3 else 4
                more.append(u[r, j, cut : min(cut + 2, t)].copy())
                if t == 7:
                    more.append(u[r, j, 6:7].copy())
                u[r, j, cut:] = 0
                excess[r] -= gain
        assert excess[r] <= 0
        extra.append((r, more))
        maxnew = max(maxnew, len(more))
    if maxnew:
        u = np.pad(u, ((0, 0), (0, maxnew), (0, 0)))
        for r, more in extra:
            for j, leaf in enumerate(more):
                u[r, width + j, : len(leaf)] = leaf
    sizes = np.count_nonzero(u, axis=2)
    assert np.all(caps[sizes].sum(1) <= 2**limit)
    dag = Circuit()
    # Compaction to the left gives each form minimum depth. Only materialize
    # subtrees that are used, including those introduced by splitting.
    for _ in range(3):
        u = dag.add(u[:, :, ::2], u[:, :, 1::2], share=True)
    dag.dictionary = dag.next - 129
    x = u[:, :, 0]
    depth = np.array([8, 0, 1, 2, 2, 3, 3, 3, 3])[sizes]

    refs = x[:, :width].copy()
    caps0 = caps[sizes[:, :width]].copy()
    for row, _ in extra:
        refs[row] = 0

    # Two donor rows supply whole pair sums. They must already use the two
    # respective chunks, so neither the donor nor the recipient pays a hidden add.
    r, i, j, k, s, t = edges.astype("i4").T
    _, aa, bb, rr = pairs.astype("i4").T
    R = np.concatenate((rr, s, t))
    I = np.concatenate((aa, i, k))
    J = np.concatenate((bb, j, j))
    # Keep the first orientation to reproduce v6 exactly. The same unordered
    # donor can be read from either endpoint, with either overall sign.
    key = (R * width + np.minimum(I, J)) * width + np.maximum(I, J)
    _, keep, inverse = np.unique(key, return_index=True, return_inverse=True)
    R, I, J = R[keep], I[keep], J[keep]
    left_id, right_id = np.split(inverse[len(rr):], 2)
    occupied = np.concatenate(
        (
            R * x.shape[1] + I,
            R * x.shape[1] + J,
            r * x.shape[1] + i,
            r * x.shape[1] + j,
            r * x.shape[1] + k,
        )
    )
    assert np.unique(occupied).size == occupied.size
    assert np.all((s != t) & (r != s) & (r != t) & (i != j) & (j != k) & (i != k))
    assert np.all((x[R, I] != 0) & (x[R, J] != 0))
    assert np.all(abs(x[s, i]) == abs(x[r, i])) and np.all(abs(x[t, k]) == abs(x[r, k]))
    left = np.sign(x[r, i]) * np.sign(x[s, i])
    right = np.sign(x[r, k]) * np.sign(x[t, k])
    values = chunks(w, p).astype("i2")
    u1 = left[:, None] * values[s, j]
    u2 = right[:, None] * values[t, j]
    assert np.array_equal(u1 + u2, values[r, j])
    dag.cancellations = int(np.count_nonzero(u1 * u2))
    if require_disjoint:
        assert dag.cancellations == 0
    before = np.count_nonzero(x) - m + dag.dictionary
    h = 1 + np.maximum(depth[R, I], depth[R, J])
    joint = dag.add(x[R, I], x[R, J], share=True)
    # Store donor sums in the original slot, schedule them also for the middle row.
    x[R, I] = joint
    x[R, J] = 0
    depth[R, I] = h
    depth[R, J] = 8
    x[r, i] = left * joint[left_id]
    x[r, k] = right * joint[right_id]
    x[r, j] = 0
    depth[r, i] = h[left_id]
    depth[r, k] = h[right_id]
    depth[r, j] = 8
    assert np.all(np.where(x != 0, 1 << depth, 0).sum(axis=1) <= 2**limit)
    dag.pair_reuse = len(R) - len(dag.layers[-1])
    dag.base = before - (len(rr) - len(np.unique(pairs[:, 0])))
    free = refs != 0
    free[R, I] = free[R, J] = False
    free[r, i] = free[r, j] = free[r, k] = False
    expected = before - len(edges) - dag.pair_reuse
    return dag, x, depth, refs, caps0, free, expected


def finish(dag, x, depth, expected, paid=0, limit=7):
    m = len(x)
    assert np.all(np.where(x != 0, 1 << depth, 0).sum(axis=1) <= 2**limit)
    # Closed lifetimes in increasing output row order. Keep the dictionary
    # resident and build each pair just in time for its first use.
    rows, slots = np.nonzero(np.abs(x) > 128 + dag.dictionary)
    ids = np.abs(x[rows, slots]) - 129 - dag.dictionary
    count = dag.next - 129 - dag.dictionary
    first = np.full(count, m, dtype="i4")
    last = np.full(count, -1, dtype="i4")
    np.minimum.at(first, ids, rows)
    np.maximum.at(last, ids, rows)
    # Paid residuals are kept resident. Their IDs precede the new pair nodes.
    first[dag.residual_start:dag.residual_start+paid] = 0
    last[dag.residual_start:dag.residual_start+paid] = m-1
    assert np.all(first <= last)
    starts = np.bincount(first, minlength=m + 1)
    ends = np.bincount(last + 1, minlength=m + 1)
    dag.live = int(np.cumsum(starts - ends).max())
    dag.refs = int(np.bincount(ids).max(initial=0))

    # Binary scheduling by availability, counting every intermediate.
    # At height h, pair all ready values, carry at most one to h+1.
    for h in range(limit):
        order = depth.argsort(axis=1, kind="stable")
        x = np.take_along_axis(x, order, axis=1)
        depth = np.take_along_axis(depth, order, axis=1)
        active = depth <= h
        stop = 2 * (x.shape[1] // 2)
        mask = active[:, 1:stop:2]
        x[:, 0:stop:2] = dag.add(x[:, 0:stop:2], np.where(mask, x[:, 1:stop:2], 0))
        x[:, 1:stop:2][mask] = 0
        depth[active] = h + 1
        depth[x == 0] = 8
    assert np.all(np.count_nonzero(x, axis=1) == 1)
    dag.out = x.sum(1, dtype="i4")

    assert dag.next - 129 == expected
    return dag


