"""Exact certificate for rigidity of a ternary right factor, group by group."""
import argparse
import csv
import ctypes as ct
from functools import lru_cache
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "v6"
sys.path.insert(0, str(OLD))
from prepare import decode, tensors
from holdout import load_all


@lru_cache
def library():
    lib = ct.CDLL(str(HERE / "minors.so"))
    arr = np.ctypeslib.ndpointer(dtype="i1", ndim=2, flags="C_CONTIGUOUS")
    lib.minors.argtypes = [ct.c_int, ct.c_int, arr, ct.c_char_p, ct.c_int]
    lib.gram.argtypes = [ct.c_int, ct.c_int, arr, np.ctypeslib.ndpointer(
        dtype="i4", ndim=2, flags="C_CONTIGUOUS")]
    return lib


def determinants(batch):
    rows, n = batch.shape
    x = np.ascontiguousarray(batch, dtype="i1")
    buf = ct.create_string_buffer(65536)
    status = library().minors(n, rows, x, buf, len(buf))
    if status < 0:
        raise ValueError("Invalid minor dimensions or output size")
    if status == 0:
        return [0] * (rows-n+1)
    values = list(map(int, buf.value.split()))
    if len(values) != rows-n+1:
        raise ValueError("Bad minor count")
    return values


def gcd_witness(w):
    # Batch b uses rows [b*(n+8), (b+1)*(n+8)), nine choices of the last row.
    n = w.shape[1]
    result = 0
    values = []
    for start in range(0, len(w)-n+1, n+8):
        batch = w[start:start+n+8]
        minors = determinants(batch)
        values.extend(minors)
        result = math.gcd(result, *minors)
        if result == 1 or len(values) >= 9*12:
            break
    return result, values


def gram(w):
    m, n = w.shape
    g = np.empty((n,n), dtype="i4")
    if library().gram(n, m, np.ascontiguousarray(w, dtype="i1"), g):
        raise ValueError("Invalid matrix dimensions")
    return g.astype("i8")


def margin(h, t):
    # Prove neither int64 product nor the absolute row sums can overflow.
    n = len(h)
    a = max(abs(int(t.max())), abs(int(t.min())))
    b = max(abs(int(h.max())), abs(int(h.min())))
    if n**3 * max(a, 1)**2 * max(b, 1) >= 2**63:
        raise OverflowError("Bound too large for exact int64 products")
    d = t.T @ (h @ t)
    diag = d.diagonal().copy()
    np.fill_diagonal(d, 0)
    return int(np.min(diag - np.abs(d).sum(axis=1)))


def energy(w):
    m, n = w.shape
    g = gram(w)
    # A numerical proposal is only accepted after an exact integer check.
    h = 3*g - m*np.eye(n, dtype="i8")
    lower = np.linalg.cholesky(h / m)
    t = np.rint(1024*np.linalg.inv(lower.T)).astype("i8")
    bound = margin(h, t)
    i, j = np.triu_indices(n, k=1)
    pair = int(np.min(g[i,i] + g[j,j] - 2*np.abs(g[i,j])))
    return bound, pair


def trial(item):
    block, kind, g = item
    w = decode(weights[block][kind][:, g, :])
    if not np.isin(w, [-1,0,1]).all():
        raise ValueError("Nonternary input")
    bound, pair = energy(w)
    divisor, values = gcd_witness(w)
    return (*item, len(w), bound, pair, divisor, len(values), " ".join(map(str, values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    os.chdir(OLD)
    weights = load_all() if args.holdout else {0: tensors()}
    todo = [(b,k,g) for k,n in [("gate",40),("up",40),("down",136)]
            for g in range(n) for b in sorted(weights)]
    path = HERE / "out" / ("holdout.csv" if args.holdout else "block0.csv")
    path.parent.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("block kind group rows margin pair_min gcd count determinants".split())
        for row in pool.imap(trial, todo):
            writer.writerow(row)
            f.flush()
    path.with_suffix(".tmp").replace(path)
