"""Ablation allowing donor reads from the first candidate."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import os

import numpy as np

from experiment import HERE, OLD, certify, extend, greedy, load_all, problem, synth, tensors


def trial(item):
    block, kind, g = item
    w, p, pre = problem(weights[block], kind == "pair", g)
    if block:
        pre = greedy(w, p)
    elif kind == "down":
        with np.load(f"plus/down-{g:03d}.npz") as f:
            pre = f["pairs"]
    edges, n = extend(w, p, pre, early=True)
    assert n == 0
    dag = synth(w, p, pre, edges)
    depth = certify(dag, w)
    return (block, kind, g, len(edges), dag.next-129, depth, dag.live, dag.refs, dag.readers,
            hashlib.sha256(edges.astype("<u2").tobytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    os.chdir(OLD)
    weights = load_all() if args.holdout else {0: tensors()}
    todo = [(b,k,g) for k,n in [("pair",40),("down",136)]
            for g in range(n) for b in sorted(weights)]
    path = HERE / "out" / ("early_holdout.csv" if args.holdout else "early.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("block kind group edges ops depth live refs readers plan_sha256".split())
        for row in pool.imap(trial, todo):
            writer.writerow(row)
            f.flush()
    path.with_suffix(".tmp").replace(path)
