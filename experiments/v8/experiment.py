"""Competing packings of one candidate set. Validate every new DAG."""
import argparse
import csv
import ctypes as ct
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "v6"
V7 = HERE.parent / "v7"
sys.path.insert(0, str(V7))
from shared import chunks, synth
from discover import problem
from greedy import greedy
from holdout import load_all
from prepare import tensors
from synth import certify

MODES = ("v7", "swap", "rare", "both")
FIELDS = ("block kind group candidates mode edges ops live dictionary depth "
          "swaps fills plan_sha256").split()


def optimize(w, widths, pairs, passes=4):
    if (w.ndim != 2 or w.shape[1] != 128 or sum(widths) != 128
            or not 3 <= len(widths) <= 24 or min(widths) < 1 or max(widths) > 8
            or not np.isin(w, [-1, 0, 1]).all()):
        raise ValueError("Invalid input or partition")
    if pairs.ndim != 2 or pairs.shape[1] != 4 or passes < 0:
        raise ValueError("Invalid pair list or pass count")
    pieces = chunks(w, widths)
    bits = 1 << np.arange(8, dtype="u2")
    codes = np.ascontiguousarray(
        (pieces > 0) @ bits + (((pieces < 0) @ bits) << 8), dtype="u2")
    pre = np.ascontiguousarray(pairs[:, [3, 1, 2]], dtype="i4")
    out = np.empty((4, codes.size // 3, 6), dtype="i4")
    stats = np.zeros(13, dtype="i4")
    f = ct.CDLL(str(HERE / "search.so")).optimize
    i32 = np.ctypeslib.ndpointer(dtype="i4", flags="C_CONTIGUOUS")
    u16 = np.ctypeslib.ndpointer(dtype="u2", flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int, ct.c_int, u16, i32, ct.c_int, i32, ct.c_int, i32, ct.c_int]
    f.restype = ct.c_int
    code = f(*codes.shape, codes, pre, len(pre), out, out.shape[1], stats, passes)
    if code:
        raise ValueError(f"Search failed ({code})")
    return [out[i, :stats[1+i]].copy() for i in range(4)], stats


def trial(item):
    block, kind, g = item
    w, p, pre = problem(weights[block], kind == "pair", g)
    if block:
        pre = greedy(w, p)
    elif kind == "down":
        with np.load(f"plus/down-{g:03d}.npz") as f:
            pre = f["pairs"]
    plans, stats = optimize(w, p, pre)
    ref = baseline[item]
    results = []
    for i, edges in enumerate(plans):
        packed = edges.astype("<u2").tobytes()
        digest = hashlib.sha256(packed).hexdigest()
        if not i:
            assert digest == ref["plan_sha256"]
            ops, live, depth = (int(ref[key]) for key in ("ops", "live", "depth"))
            dictionary = dictionaries[item]
        else:
            dag = synth(w, p, pre, edges)
            ops, live, dictionary = dag.next - 129, dag.live, dag.dictionary
            assert dictionary == dictionaries[item]
            assert int(ref["ops"]) - ops == len(edges) - len(plans[0])
            depth = certify(dag, w)
        if i % 2:
            assert len(edges) == len(plans[i-1]) + stats[5+i] + stats[9+i]
        results.append((*item, stats[0], MODES[i], len(edges), ops, live, dictionary,
                        depth, stats[5+i], stats[9+i], digest))
    return results


def table(name):
    with (V7 / "out" / f"{name}.csv").open() as f:
        return {(int(r["block"]), r["kind"], int(r["group"])): r
                for r in csv.DictReader(f)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    os.chdir(OLD)
    baseline = table("early_holdout" if args.holdout else "early")
    dictionaries = {k:int(r["dictionary"]) for k,r in
                    table("holdout" if args.holdout else "block0").items()}
    weights = load_all() if args.holdout else {0: tensors()}
    (HERE / "out").mkdir(exist_ok=True)
    todo = [(b,k,g) for k,n in [("pair",40),("down",136)]
            for g in range(n) for b in sorted(weights)]
    path = HERE / "out" / ("holdout.csv" if args.holdout else "block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for group in pool.imap(trial, todo):
            writer.writerows(group)
            f.flush()
    path.with_suffix(".tmp").replace(path)
