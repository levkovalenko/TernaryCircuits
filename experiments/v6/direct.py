"""Generate ordinary repeated pairs for down before trying cancellations."""

import csv
from pathlib import Path

import numpy as np

from discover import chunks, problem, solve
from prepare import tensors
from v5.solve import candidates, optimal


def direct(w, p):
    x = chunks(w, p)
    c = x.astype("i2") @ (3 ** np.arange(8, dtype="i2"))
    opts = candidates(c, False)
    cap = np.array([0, 1, 2, 4, 4, 8, 8, 8, 8])[np.count_nonzero(x, axis=2)]
    room = 128 - cap.sum(1)

    def cost(i, j, r):
        return abs(cap[r, i] - cap[r, j])

    # Base conflicts solved exactly. Then filter for depth feasibility.
    use, largest = optimal(
        [v for v in opts if all(cost(v[0], v[1], r) <= room[r] for r in v[2])]
    )
    pre = []
    for z, (i, j, rr) in enumerate(use):
        available = [r for r in rr if cost(i, j, r) <= room[r]]
        if len(available) < 2:
            continue
        for r in available:
            room[r] -= cost(i, j, r)
            pre.append((z, i, j, r))
    return np.array(pre, dtype="i4").reshape(-1, 4), largest


def trial(g):
    w, p, _ = problem(raw, False, g)
    pre, largest = direct(w, p)
    edges, control, stats = solve(w, p, pre)
    np.savez_compressed(
        f"plus/down-{g:03d}.npz",
        edges=edges.astype("u2"),
        control=control.astype("u2"),
        pairs=pre.astype("u2"),
    )
    return (g, len(pre) - len(np.unique(pre[:, 0])), largest, len(edges), *stats)


if __name__ == "__main__":
    import multiprocessing
    import sys

    raw = tensors()
    Path("plus").mkdir(exist_ok=True)
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 2
        ) as pool,
        open("out/plus.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "ordinary_saving",
                "max_component",
                "selected",
                "candidates",
                "cancelling_candidates",
                "cancelling_used",
                "neutralized_coordinates",
                "control",
            ]
        )
        for row in pool.imap(trial, range(136)):
            writer.writerow(row)
            f.flush()
