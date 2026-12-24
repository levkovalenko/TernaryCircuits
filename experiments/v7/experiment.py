"""Reproduce the v6 greedy prefix, extend it and certify each new circuit."""
import argparse
import csv
import ctypes as ct
import hashlib
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from shared import chunks, synth
from discover import problem
from greedy import greedy
from holdout import load_all
from prepare import tensors
from synth import certify

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "v6"


def extend(w, widths, pairs, early=False):
    if (w.ndim != 2 or w.shape[1] != 128 or sum(widths) != 128
            or not 3 <= len(widths) <= 24 or min(widths) < 1 or max(widths) > 8
            or not np.isin(w, [-1, 0, 1]).all()):
        raise ValueError("Invalid input or partition")
    if pairs.ndim != 2 or pairs.shape[1] != 4:
        raise ValueError("Expected (id, i, j, row)")
    pieces = chunks(w, widths)
    bits = 1 << np.arange(8, dtype="u2")
    codes = np.ascontiguousarray(
        (pieces > 0) @ bits + (((pieces < 0) @ bits) << 8), dtype="u2")
    pre = np.ascontiguousarray(pairs[:, [3, 1, 2]], dtype="i4")
    # Each recipient consumes at least three private slots.
    result = np.empty((codes.size // 3, 6), dtype="i4")
    prefix = ct.c_int()
    f = ct.CDLL(str(HERE / "sharing.so")).extend
    i32 = np.ctypeslib.ndpointer(dtype="i4", ndim=2, flags="C_CONTIGUOUS")
    u16 = np.ctypeslib.ndpointer(dtype="u2", ndim=2, flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int, ct.c_int, u16, i32, ct.c_int, i32,
                  ct.c_int, ct.POINTER(ct.c_int), ct.c_int]
    f.restype = ct.c_int
    n = f(*codes.shape, codes, pre, len(pre), result, len(result), ct.byref(prefix), int(early))
    if n < 0:
        raise ValueError(f"Search failed ({n})")
    return result[:n].copy(), prefix.value


def trial(item):
    block, kind, g = item
    pair = kind == "pair"
    w, p, pre = problem(weights[block], pair, g)
    if block:
        pre = greedy(w, p)
    else:
        folder = "plans" if pair else "plus"
        with np.load(f"{folder}/{kind}-{g:03d}.npz") as f:
            if not pair:
                pre = f["pairs"]
            original = f["edges"]
    edges, n = extend(w, p, pre)
    if not block:
        np.testing.assert_array_equal(edges[:n], original)
    old = synth(w, p, pre, edges[:n])
    assert old.next - 129 == baseline[item], (item, old.next - 129, baseline[item])
    new = synth(w, p, pre, edges)
    depth = certify(new, w)
    assert old.next - new.next == len(edges) - n
    assert old.dictionary == new.dictionary
    delta = edges[n:].astype("<u2").tobytes()
    digest = hashlib.sha256(delta).hexdigest()
    if not block:
        (HERE / "deltas" / f"{kind}-{g:03d}.dat").write_bytes(delta)
    return (block, kind, g, n, len(edges)-n, old.next-129, new.next-129,
            depth, old.dictionary, old.live, new.live, old.refs, new.refs,
            new.readers, digest)


def load_baseline():
    result = {}
    for file, kind in [("check", "pair"), ("pluscheck", "down")]:
        with open(f"out/{file}.csv") as f:
            for r in csv.DictReader(f):
                if r.get("kind", kind) == kind and r["mode"] == "edges":
                    result[0, kind, int(r["group"])] = int(r["ops"])
    with open("out/holdout.csv") as f:
        for r in csv.DictReader(f):
            result[int(r["block"]), r["kind"], int(r["group"])] = int(r["v6"])
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    os.chdir(OLD)
    baseline = load_baseline()
    weights = load_all() if args.holdout else {0: tensors()}
    (HERE / "deltas").mkdir(exist_ok=True)
    (HERE / "out").mkdir(exist_ok=True)
    todo = [(b,k,g) for k,n in [("pair",40),("down",136)]
            for g in range(n) for b in sorted(weights)]
    path = HERE / "out" / ("holdout.csv" if args.holdout else "block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("block kind group v6_edges added v6 v7 depth dictionary live6 live7 refs6 refs7 readers delta_sha256".split())
        for row in pool.imap(trial, todo):
            writer.writerow(row)
            f.flush()
    path.with_suffix(".tmp").replace(path)
