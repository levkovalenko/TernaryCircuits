"""Audit the archived witness rows and, optionally, recompute sample minors."""
import argparse
import csv
import math
from pathlib import Path


def records():
    for name in ("block0", "holdout"):
        with (Path(__file__).parent / "out" / f"{name}.csv").open() as f:
            yield from csv.DictReader(f)


def audit():
    expected = {(b,k,i) for b in (0,31,63)
                for k, count in (("gate",40),("up",40),("down",136))
                for i in range(count)}
    data = list(records())
    total = 0
    for r in data:
        expected.remove((int(r["block"]), r["kind"], int(r["group"])))
        m = 5120 if r["kind"] == "down" else 17408
        minors = list(map(int, r["determinants"].split()))
        if not (int(r["rows"]) == m and int(r["margin"]) > 0
                and int(r["pair_min"]) > m and len(minors) == int(r["count"])
                and len(minors) > 0 and math.gcd(*minors) == int(r["gcd"]) == 1):
            raise ValueError(f"Failed at {r['block']} {r['kind']} {r['group']}")
        total += len(minors)
    if expected:
        raise ValueError("Missing groups")
    print(f"{len(data)} groups, {total} minors, all gcds 1")
    for block in (0,31,63):
        for kind in ("gate","up","down"):
            rows = [r for r in data if int(r["block"]) == block and r["kind"] == kind]
            low = min(int(r["margin"]) for r in rows)
            pair = min(int(r["pair_min"]) for r in rows)
            m = int(rows[0]["rows"])
            print(block, kind, len(rows), "min margin", low, "min pair", pair,
                  "rows", m, "ratio", round(pair/m, 6))


def determinant(a):
    # Independent Python integer elimination with row pivots, one square at a time.
    rows = a.tolist()
    n = len(rows)
    sign, previous = 1, 1
    for j in range(n-1):
        pivot = next((i for i in range(j, n) if rows[i][j]), None)
        if pivot is None:
            return 0
        if pivot != j:
            sign *= -1
            rows[pivot], rows[j] = rows[j], rows[pivot]
        p = rows[j][j]
        for i in range(j+1, n):
            t = rows[i][j]
            for k in range(j+1, n):
                value, rem = divmod(p * rows[i][k] - t * rows[j][k], previous)
                if rem:
                    raise ArithmeticError("Non-exact division")
                rows[i][k] = value
        previous = p
    return sign*rows[-1][-1]


def sample(holdout):
    from contextlib import chdir
    import numpy as np
    from certificate import OLD, decode, load_all, tensors, gram
    with chdir(OLD):
        weights = {0: tensors()}
        if holdout:
            weights.update(load_all())
    seen = 0
    for r in records():
        block = int(r["block"])
        if block not in weights or int(r["group"]) != 0:
            continue
        w = decode(weights[block][r["kind"]][:,0,:])
        np.testing.assert_array_equal(gram(w), w.astype("i8").T @ w.astype("i8"))
        values = r["determinants"].split()
        for index in (0, len(values)-1):
            offset, last = divmod(index, 9)
            base = 136*offset
            rows = [*range(base,base+127),base+127+last]
            if determinant(w[rows]) != int(values[index]):
                raise ArithmeticError("Independent determinant mismatch")
        seen += 1
    print("Independently checked", 2*seen, "minors and", seen, "Gram matrices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    audit()
    if args.sample:
        sample(args.holdout)
