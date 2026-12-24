"""Audit lifetimes exactly for the v10 selectors and compare row schedules."""
import argparse
import csv
import hashlib
import multiprocessing as mp
from pathlib import Path
import numpy as np

from order import partition_order, uses, intervals, discard

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BUDGETS = (53000,54000,56000,58000,60000,62000,64000,68000,72000,76000)
FRACTIONS = (0,25,50,75)
FIELDS = ("block kind group method policy budget permanent peak extra ops "
          "order_sha256").split()


def trial(item):
    from reconstruct import cache_path
    ref = refs[item]
    dictionary, paid, original = [int(ref[k]) for k in ("dictionary","paid","ops")]
    permanent = 128+dictionary+paid
    with np.load(cache_path(item)) as data:
        assert data["sha"].item()==ref["plan_sha256"]
        m,rows,ids = uses(data,dictionary,paid)
    orders = {"original":np.arange(m,dtype="i4"),
              "partition":partition_order(m,rows,ids)}
    results = []
    for method,order in orders.items():
        peak,mandatory,gaps,sites = intervals(m,rows,ids,order)
        digest = hashlib.sha256(order.astype("<u2").tobytes()).hexdigest()
        if method=="original":
            assert peak+paid==int(ref["live"])
        results.append((*item,method,"keep",permanent+peak,permanent,
                        permanent+peak,0,original,digest))
        budgets = [(f"cap{b}", b) for b in BUDGETS]
        if method=="partition":
            floor = int(mandatory.max())
            budgets.extend((f"pct{q}",permanent+floor+(peak-floor)*q//100) for q in FRACTIONS)
        for policy, budget in budgets:
            if budget>=permanent+peak:
                extra,measured = 0,peak
            else:
                dropped,measured = discard(mandatory,gaps,budget-permanent)
                extra = int(dropped.sum())
                if item==(0,"pair",0) and method=="partition" and policy=="cap58000":
                    # Occurrences numbered in natural row-major order, before permutation.
                    np.savez_compressed(OUT / "example.npz", order=order.astype("<u2"),
                                        recompute=sites[dropped].astype("<u4"),
                                        budget=budget, permanent=permanent,
                                        dictionary=dictionary, paid=paid, peak=measured,
                                        original=original)
            results.append((*item,method,policy,budget,permanent,permanent+measured,
                            extra,original+extra,digest))
    return results


if __name__=="__main__":
    from reconstruct import records
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    refs=records(args.holdout)
    path=OUT / ("holdout.csv" if args.holdout else "block0.csv")
    OUT.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for group in pool.imap(trial,refs):
            writer.writerows(group)
            f.flush()
    path.with_suffix(".tmp").replace(path)
