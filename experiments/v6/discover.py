import ctypes as ct
from pathlib import Path

import numpy as np

from prepare import decode, group, tensors
from v5.depth import optimal_widths


def chunks(w, widths):
    a = np.zeros((len(w), len(widths), 8), dtype="i1")
    start = 0
    for i, k in enumerate(widths):
        a[:, i, :k] = w[:, start : start + k]
        start += k
    assert start == 128
    return a


def solve(w, widths, pairs, mode=1, budget=128):
    if (
        w.ndim != 2
        or len(w) == 0
        or sum(widths) != 128
        or w.shape[1] != 128
        or not np.isin(w, [-1, 0, 1]).all()
    ):
        raise ValueError("Expected 128 ternary coefficients per row")
    if len(widths) > 24 or any(k < 1 or k > 8 for k in widths):
        raise ValueError("Invalid chunk widths")
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 4
        or np.any(pairs < 0)
        or np.any(pairs[:, 1:3] >= len(widths))
        or np.any(pairs[:, 3] >= len(w))
    ):
        raise ValueError("Invalid pair references")
    t = chunks(w, widths)
    pow2 = 1 << np.arange(8, dtype="u2")
    c = np.ascontiguousarray((t > 0) @ pow2 + (((t < 0) @ pow2) << 8), dtype="u2")
    pre = np.ascontiguousarray(pairs[:, [3, 1, 2]], dtype="i4")
    lib = ct.CDLL(str(Path("search.so").resolve()))
    f = lib.search

    def ptr(ty):
        return np.ctypeslib.ndpointer(dtype=ty, flags="C_CONTIGUOUS")

    f.argtypes = [ct.c_int] * 4 + [
        ptr("u2"),
        ptr("i4"),
        ct.c_int,
        ptr("i4"),
        ptr("i4"),
        ptr("i8"),
    ]
    f.restype = ct.c_int
    stats = np.zeros(5, dtype="i8")
    out = np.empty((c.size // 7, 6), dtype="i4")
    control = np.empty_like(out)
    n = f(*c.shape, budget, mode, c, pre, len(pre), out, control, stats)
    if n < 0:
        raise ValueError(n)
    return out[:n].copy(), control[: stats[4]].copy(), stats


def problem(raw, pair, g):
    if pair:
        return group(raw, g), (8,) * 16, np.load(f"v5/all-{g:02d}.npy")
    return (
        decode(raw["down"][:, g, :]),
        optimal_widths()[1],
        np.empty((0, 4), dtype="i4"),
    )


def trial(info):
    pair, g = info
    name = "pair" if pair else "down"
    data = problem(raw, pair, g)
    edges, control, stats = solve(*data)
    np.savez_compressed(
        f"plans/{name}-{g:03d}.npz",
        edges=edges.astype("u2"),
        control=control.astype("u2"),
    )
    return (name, g, len(edges), *stats)


if __name__ == "__main__":
    import csv
    import multiprocessing
    import sys

    raw = tensors()
    Path("out").mkdir(exist_ok=True)
    Path("plans").mkdir(exist_ok=True)
    todo = [(True, g) for g in range(40)] + [(False, g) for g in range(136)]
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 3
        ) as pool,
        open("out/search.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "kind",
                "group",
                "selected",
                "candidates",
                "cancelling_candidates",
                "cancelling_used",
                "neutralized_coordinates",
                "control",
            ]
        )
        for row in pool.imap(trial, todo):
            writer.writerow(row)
            f.flush()
