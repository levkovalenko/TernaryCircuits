from contextlib import chdir
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD15 = HERE.parent / "v15"
sys.path.insert(0, str(OLD15))
from second import read, resultpath
from inputs import OLD, c, matrix
from product import compile_product, digest
from replay import lower, execute
from codec import measure
from limits import whole_segments, projections, fixed_terms, distinct_bound, populations, typical


def investigate(ref):
    key = int(ref["block"]), ref["kind"], int(ref["group"])
    h = int(ref["height"])
    state = read(resultpath(key, h))
    factors = compile_product(state)[0]
    assert digest(factors) == ref["sha256"]
    layers, dest = lower(factors)
    w = matrix(raw, key)
    assert w.dtype == np.int8
    np.testing.assert_array_equal(execute(layers, dest, np.eye(128, dtype="i4")), w)
    d, minimum, bound = distinct_bound(w)
    uniform, matched = populations(w)
    tags, support, target = projections(w, layers, state[-2], state[-1])
    lower_terms = fixed_terms(tags, support, target)
    actual = np.count_nonzero(dest, axis=1)
    assert (lower_terms <= actual).all() and (actual >= 1).all()
    paid = len(tags)
    ops = int(actual.sum())+paid-len(w)
    assert ops == int(ref["ops"])
    row = dict(block=key[0], kind=key[1], group=key[2], height=h,
               rows=len(w), nnz=np.count_nonzero(w), distinct=d, minimum=minimum,
               general=bound, uniform=typical(uniform,len(w)), matched=typical(matched,len(w)),
               paid=paid, fixed=paid+int(lower_terms.sum())-len(w), ops=ops)
    local, independent, repeats, built, reused = whole_segments(target, state[-1])
    row.update(local=local, independent=independent, repeats=repeats,
               whole=local+independent-repeats, built=built, reused=reused,
               construct=built+independent-reused)
    row.update(measure(layers, dest))
    return row


def load_data(holdout):
    global raw
    with chdir(OLD):
        raw = {0: c.base.tensors()}
        if holdout:
            raw.update(c.base.load_all())


def run(holdout, jobs):
    import multiprocessing as mp
    load_data(holdout)
    name = "holdout.csv" if holdout else "block0.csv"
    with (OLD15/"out"/("product-"+name)).open() as f:
        refs = list(csv.DictReader(f))
    with mp.get_context("fork").Pool(jobs) as pool:
        rows = list(pool.imap(investigate, refs))
    with (HERE/"out"/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(args.holdout, args.jobs)
