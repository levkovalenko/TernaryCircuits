"""Reconstruct the archived v10 graphs, with a temporary local selector cache."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V10 = HERE.parent / "v10"
sys.path.insert(0, str(V10))
import search_dictionary as base


def records(holdout):
    name = "holdout" if holdout else "block0"
    with (V10 / "out" / f"{name}.csv").open() as f:
        return {(int(r["block"]), r["kind"], int(r["group"])): r
                for r in csv.DictReader(f) if r["level"] == "2"}


def cache_path(item):
    b, k, g = item
    return HERE / "cache" / f"{b}-{k}-{g:03d}.npz"


def trial(item):
    ref = refs[item]
    w, p, state = base.base_plan(weights[item[0]], item, best)
    plan = base.propose(w, p, state)
    digest = hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest()
    assert digest == ref["plan_sha256"]
    dag, _, paid = base.construct(state, plan)
    assert (dag.next-129, dag.dictionary, paid, dag.live) == tuple(
        int(ref[k]) for k in ("ops", "dictionary", "paid", "live"))
    assert base.certify(dag, w) == 7
    layers = dag.layers[:dag.dictionary_layers]
    pairs = np.concatenate(layers)
    lo = 129 + dag.dictionary
    residual = lo + dag.residual_start
    # Every nonresident value must cost one add from permanent sources.
    sources = abs(pairs[dag.dictionary:])
    assert np.all((sources < lo) | ((sources >= residual) & (sources < residual+paid)))
    assert np.max(abs(pairs[:dag.dictionary])) < lo
    assert np.count_nonzero(dag.selector) - len(w) + len(pairs) == dag.next-129
    path = cache_path(item)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, selector=dag.selector, pairs=pairs, residual=residual,
                 lengths=np.array(list(map(len, layers)), dtype="i4"),
                 sha=digest)
    path.with_suffix(".tmp").replace(path)
    return item


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--holdout", action="store_true")
    args = cli.parse_args()
    os.chdir(base.OLD)
    refs = records(args.holdout)
    best = base.table(args.holdout)
    weights = base.load_all() if args.holdout else {0: base.tensors()}
    (HERE / "cache").mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for i, key in enumerate(pool.imap(trial, refs), 1):
            if i % 20 == 0 or i == len(refs):
                print(f"{i}/{len(refs)} checked", key, flush=True)
