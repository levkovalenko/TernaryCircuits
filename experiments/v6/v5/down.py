"""Generate and validate the down circuits with a depth cap using Kraft's inequality."""

import csv

import numpy as np

from prepare import decode, tensors

from .circuit import Circuit
from .depth import measure, optimal_widths


def synth(w, p):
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
    # At height h, pair all ready values, carry at most one to h+1.
    for h in range(7):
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
    assert dag.next - 129 == dag.dictionary + np.count_nonzero(sizes) - m
    return dag


def test(g):
    w = decode(raw[:, g, :])
    reports = []
    for name, p in [("8", (8,) * 16), ("mixed", optimal_widths()[1])]:
        dag = synth(w, p)
        depth = dag.depths()
        assert depth.max() == 7 and np.count_nonzero(w, axis=1).max() > 64
        np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i1")), w)
        d, _, _, extra, full, _ = measure(w, p)
        assert dag.next - 129 == full - d + dag.dictionary
        reports.append(
            (g, name, dag.dictionary, extra, dag.next - 129, depth.max(), depth.mean())
        )
    return reports


if __name__ == "__main__":
    import multiprocessing
    import sys

    raw = tensors()["down"]
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 3
        ) as pool,
        open("results/pruned.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["group", "width", "dictionary", "splits", "ops", "depth", "mean_depth"]
        )
        for record in pool.imap(test, range(136)):
            writer.writerows(record)
            f.flush()
