"""Build a seven-level linear circuit from a preselected compensation schedule."""

import csv

import numpy as np

from discover import chunks, problem
from prepare import tensors
from v5.circuit import Circuit


def synth(w, p, pairs, edges, limit=7, require_disjoint=False):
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
    excess = caps[sizes].sum(1) - 128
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
    assert np.all(caps[sizes].sum(1) <= 128)
    dag = Circuit()
    # Compaction to the left gives each form minimum depth. Only materialize
    # subtrees that are used, including those introduced by splitting.
    for _ in range(3):
        u = dag.add(u[:, :, ::2], u[:, :, 1::2], share=True)
    dag.dictionary = dag.next - 129
    x = u[:, :, 0]
    depth = np.array([8, 0, 1, 2, 2, 3, 3, 3, 3])[sizes]

    # Two donor rows supply whole pair sums. They must already use the two
    # respective chunks, so neither the donor nor the recipient pays a hidden add.
    r, i, j, k, s, t = edges.astype("i4").T
    _, aa, bb, rr = pairs.astype("i4").T
    R = np.concatenate((rr, s, t))
    I = np.concatenate((aa, i, k))
    J = np.concatenate((bb, j, j))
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
    x[r, i] = left * x[s, i]
    x[r, k] = right * x[t, k]
    x[r, j] = 0
    depth[r, i] = depth[s, i]
    depth[r, k] = depth[t, k]
    depth[r, j] = 8
    assert np.all(np.where(x != 0, 1 << depth, 0).sum(axis=1) <= 2**limit)
    dag.pair_reuse = len(R) - len(dag.layers[-1])
    dag.base = before - (len(rr) - len(np.unique(pairs[:, 0])))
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

    assert dag.next - 129 == before - len(edges) - dag.pair_reuse
    return dag


def make(data, name, g, mode="edges"):
    with np.load(f"plans/{name}-{g:03d}.npz") as f:
        edges = f[mode]
    return synth(*data, edges, require_disjoint=(mode == "control"))


def certify(dag, w):
    # Evaluate all 128 basis directions using signed integer arithmetic.
    # Within seven layers coefficient magnitudes cannot exceed 128.
    d = dag.depths()
    assert d.max() == 7 and np.count_nonzero(w, axis=1).max() > 64
    step = 32 if len(w) > 10000 else 128
    eye = np.eye(128, dtype="i2")
    for start in range(0, 128, step):
        v = dag.evaluate(eye[:, start : start + step])
        np.testing.assert_array_equal(v, w[:, start : start + step])
    return int(d.max())


def run(item):
    pair, g = item
    data = problem(raw, pair, g)
    name = "pair" if pair else "down"
    result = []
    for mode in ("edges", "control"):
        dag = make(data, name, g, mode)
        depth = certify(dag, data[0])
        result.append(
            (
                name,
                g,
                mode,
                dag.base,
                dag.dictionary,
                dag.pair_reuse,
                dag.cancellations,
                dag.next - 129,
                depth,
            )
        )
    return result


if __name__ == "__main__":
    import multiprocessing
    import sys

    raw = tensors()
    todo = [(True, g) for g in range(40)] + [(False, g) for g in range(136)]
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 2
        ) as pool,
        open("out/check.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "kind",
                "group",
                "mode",
                "base",
                "dictionary",
                "pair_reuse",
                "neutralized",
                "ops",
                "depth",
            ]
        )
        for record in pool.imap(run, todo):
            writer.writerows(record)
            f.flush()
