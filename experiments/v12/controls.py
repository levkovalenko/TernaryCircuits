"""Matched controls for ternary circuits. Sample by stride, never by measured savings."""
import argparse
import csv
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v10"))
import search_dictionary as base
from prepare import group, decode
from v5.depth import optimal_widths

SEEDS = (13, 37, 101)
GROUPS = {"pair": range(0, 40, 10), "down": range(0, 136, 17)}
VARIANTS = [("real", 0)] + [
    (name, seed) for seed in SEEDS for name in ("columns", "rows", "signs")
]
FIELDS = ("block kind group control seed naive dictionary pre_savings triples "
          "before_residual residual_savings ops live depth sha256").split()


def transform(w, variant, seed, block, kind, g):
    if variant == "real":
        return w
    rng = np.random.default_rng([seed,block,int(kind=="down"),g,
                                 ("rows","signs","columns").index(variant)])
    if variant == "rows":
        x = rng.permuted(w, axis=1)
    elif variant == "columns":
        x = np.ascontiguousarray(w[:,rng.permutation(w.shape[1])])
    elif variant == "signs":
        x = w.copy()
        for row in x:
            mask = row != 0
            row[mask] = rng.permutation(row[mask])
        assert np.array_equal(x==0, w==0)
    else:
        raise ValueError(variant)
    # Equal signed sum and support size fix the complete per-row histogram.
    assert np.array_equal(x.sum(axis=1), w.sum(axis=1))
    assert np.array_equal(np.count_nonzero(x,axis=1), np.count_nonzero(w,axis=1))
    return x


def trial(item):
    block, kind, g, variant, seed = item
    w = (group(weights[block], g) if kind=="pair"
         else decode(weights[block]["down"][:,g,:]))
    w = transform(w, variant, seed, block, kind, g)
    _,metrics = synthesize(w,kind)
    return (*item,*metrics)


def synthesize(w,kind):
    widths = (8,)*16 if kind=="pair" else optimal_widths()[1]
    # The same pre-selection and v8 mode are used on real and shuffled data.
    pre = base.greedy(w,widths)
    plans, _ = base.v8.optimize(w,widths,pre)
    edges = plans[base.v8.MODES.index("both")]
    state = base.prefix(w,widths,pre,edges)
    extra = base.propose(w,widths,state,2)
    dag, atoms, paid = base.construct(state,extra)
    depth = base.certify(dag,w)
    assert state[-1] - (dag.next-129) == len(extra)-atoms-paid
    return dag, (int(np.count_nonzero(w))-len(w), dag.dictionary, dag.pair_reuse,
            len(edges), state[-1],len(extra)-atoms-paid,dag.next-129,
            dag.live,depth,hashlib.sha256(w.tobytes()).hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--holdout", action="store_true")
    cli.add_argument("--jobs", type=int, default=3)
    args = cli.parse_args()
    os.chdir(base.OLD)
    weights = base.load_all() if args.holdout else {0: base.tensors()}
    items = [(b,k,g,v,s) for k,groups in GROUPS.items() for g in groups
             for b in sorted(weights) for v,s in VARIANTS]
    path = HERE / "out" / ("holdout.csv" if args.holdout else "block0.csv")
    path.parent.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for row in pool.imap(trial,items):
            writer.writerow(row)
            f.flush()
    path.with_suffix(".tmp").replace(path)
