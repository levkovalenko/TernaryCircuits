"""Nonadjacent shared pairs over short signed partial sums."""

import ctypes as ct
from pathlib import Path

import numpy as np

from tree import Graph, build


def match(a, offset):
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("pairs.so")))
    array = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags="C_CONTIGUOUS")
    lib.match_pairs.argtypes = [array, ct.c_int, ct.c_int, ct.c_int, array]
    lib.match_pairs.restype = ct.c_int
    ops = np.empty((a.size // 2, 2), dtype=np.int32)
    if a.size > 10_000_000 or a.shape[1] > 40:
        raise ValueError("Too many pairs")
    count = lib.match_pairs(a, *a.shape, offset, ops)
    if count < 0:
        raise ValueError("Pair encoding overflow")
    return ops[:count].copy()


def flexible(w, parts):
    _m, n = w.shape
    layers = []
    roots = []
    offset = n + 1
    for cols in np.array_split(np.arange(n), parts):
        g = build(w[:, cols])

        def remap(ref, g=g, cols=cols, offset=offset):
            idx = np.abs(ref)
            return np.sign(ref) * np.where(
                idx <= g.n, idx + int(cols[0]), idx + offset - g.n - 1
            )

        layers.extend(remap(layer) for layer in g.layers)
        roots.append(remap(g.outputs))
        offset += g.size
    a = np.ascontiguousarray(np.column_stack(roots), dtype=np.int32)
    initial = offset - n - 1
    pairs = match(a, offset)
    layers.append(pairs)
    offset += len(pairs)
    # Row-local balanced reduction, no hypothetical credit for unused nodes.
    while a.shape[1] > 1:
        if a.shape[1] % 2:
            a = np.pad(a, ((0, 0), (0, 1)))
        left, right = a[:, 0::2], a[:, 1::2]
        active = (left != 0) & (right != 0)
        layer = np.column_stack([left[active], right[active]])
        layers.append(layer)
        a = left + right
        a[active] = np.arange(offset, offset + len(layer))
        offset += len(layer)
    return Graph(n, layers, a[:, 0]), initial, len(pairs)


if __name__ == "__main__":
    from bonsai import decode, load

    w, _ = decode(load()[:, 0])
    for p in (16, 18, 20, 22, 24, 26, 28, 30, 32):
        g, initial, pairs = flexible(w, p)
        np.testing.assert_array_equal(g.evaluate(np.eye(128, dtype=np.int16)), w)
        print(p, initial, pairs, g.size, flush=True)
