"""Dyadic lifting of Q8_0 and grouping repeated weight scales. NumPy only."""

import csv

import numpy as np

from prepare import decode, scales, tensors

D = 2**24
E = 2**18


def f32quant(x):
    x = x.reshape(len(x), -1, 4, 32)
    a = np.max(abs(x), axis=-1)
    inv = np.divide(np.float32(127), a, out=np.zeros_like(a), where=a != 0)
    q = np.rint(x * inv[..., None]).astype("i1")
    d = (a / np.float32(127)).astype("f2").astype("f4")
    assert np.isfinite(d).all()
    return q, d


def plan(s):
    # Sort by exact half values, separately in each output row.
    rows, groups = s.shape
    p = np.argsort(s, kind="stable")
    flat = (p + groups * np.arange(rows)[:, None]).ravel()
    sorted_s = s.ravel()[flat]
    head = np.r_[True, sorted_s[1:] != sorted_s[:-1]]
    head[::groups] = True
    start = np.flatnonzero(head)
    first = np.flatnonzero(start % groups == 0)
    return flat, start, first, sorted_s[start]


def rel(a, b):
    a = a.astype("f8")
    b = b.astype("f8")
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


def calculate(name, raw, x):
    rows, groups, _ = raw.shape
    s = scales(raw).astype("f4")
    es = (s.astype("f8") * E).astype("i8")
    assert np.all(es / E == s)
    flat, start, first, unique = plan(s)
    us = (unique.astype("f8") * E).astype("i8")
    q, d = f32quant(x)
    a = (d.astype("f8") * D).astype("i8")
    assert np.array_equal(a / D, d)
    # Triangle bound for each input summand, computed in Python integers.
    bound = int(abs(es).max()) * int(abs(a).max()) * 127 * groups * 128
    if bound >= 2**63:
        raise OverflowError("Use a wider accumulator")
    batch = len(x)
    raw_sum = np.zeros((batch, rows, groups), dtype="i8")
    lift_sum = np.empty_like(raw_sum)
    stock = np.empty((batch, rows, groups), dtype="f4")
    lifted = np.empty_like(stock)
    for g in range(groups):
        w = decode(raw[:, g, :])
        t = np.empty((batch, rows, 4), dtype="i4")
        for h in range(4):
            t[:, :, h] = (
                q[:, g, h].astype("i4") @ w[:, 32 * h : 32 * (h + 1)].astype("i4").T
            )
        raw_sum[:, :, g] = (a[:, None, g] * t).sum(-1)
        stock[:, :, g] = (d[:, None, g] * t.astype("f4")).sum(-1)
        z = (a[:, g, :, None] * q[:, g]).reshape(batch, 128)
        lift_sum[:, :, g] = z @ w.astype("i8").T
        # Explicit tree for reproducible FP32 order.
        u = (d[:, g, :, None] * q[:, g]).reshape(batch, 128)
        for k in range(batch):
            v = w * u[k]
            while v.shape[1] > 1:
                v = v[:, ::2] + v[:, 1::2]
            lifted[k, :, g] = v[:, 0]
    np.testing.assert_array_equal(raw_sum, lift_sum)
    exact = (raw_sum * es).sum(-1)
    partial = np.add.reduceat(lift_sum.reshape(batch, -1)[:, flat], start, axis=1)
    folded = np.add.reduceat(partial * us, first, axis=1)
    np.testing.assert_array_equal(exact, folded)
    oracle = exact.astype("f8") / (D * E)
    y0 = (stock * s).sum(-1)
    y1 = (lifted * s).sum(-1)
    z = np.add.reduceat(lifted.reshape(batch, -1)[:, flat], start, axis=1)
    y2 = np.add.reduceat(z * unique, first, axis=1)
    # Multiplication count for the factored per-output expression before lifting.
    print(name, rows, groups, rows * groups, len(start), bound, flush=True)
    stats = (
        name,
        rows,
        groups,
        rows * groups,
        len(start),
        int(np.diff(np.r_[first, len(start)]).min()),
        int(np.diff(np.r_[first, len(start)]).max()),
        bound,
    )
    errors = [
        (
            name,
            j,
            rel(y0[j], oracle[j]),
            rel(y1[j], oracle[j]),
            rel(y2[j], oracle[j]),
            rel(y2[j], y0[j]),
            np.count_nonzero(y2[j] != y0[j]),
        )
        for j in range(batch)
    ]
    return stats, errors


if __name__ == "__main__":
    t = tensors()
    rng = np.random.default_rng(5011)
    all_stats = []
    all_errors = []
    for n, width in [("gate", 5120), ("up", 5120), ("down", 17408)]:
        if n != "up":
            x = rng.standard_normal((8, width)).astype("f4")
            x[0] = 0
            x[1] = 1
            x[2, ::2] = 127
            x[2, 1::2] = -127
            x[3] *= np.exp2(np.arange(width) // 32 % 9 - 5).astype("f4")
        stats, errors = calculate(n, t[n], x)
        all_stats.append(stats)
        all_errors.extend(errors)
    for name, cols, records in [
        (
            "scales",
            "projection,rows,groups,before,after,min_per_row,max_per_row,max_abs_bound",
            all_stats,
        ),
        (
            "errors",
            "projection,case,stock_exact,lift_exact,fold_exact,fold_stock,changed_floats",
            all_errors,
        ),
    ]:
        with open(f"results/{name}.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(cols.split(","))
            writer.writerows(records)
