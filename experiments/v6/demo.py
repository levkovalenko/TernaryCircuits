"""One FFN, synthetic input, exact dyadic accumulation for each linear map."""

import hashlib
from pathlib import Path

import numpy as np

from pluscheck import plus
from prepare import decode, group, scales, tensors
from scale import D, E, f32quant, plan, rel
from synth import make
from v5.depth import optimal_widths


def rotate(x, signs):
    z = (x * signs).reshape(len(x), -1, 1024).copy()
    for i in range(10):
        v = z.reshape(-1, 2, 2**i)
        a, b = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0] = a + b
        v[:, 1] = a - b
    return z.reshape(x.shape) / np.float32(32)


def project(t, x, pair):
    q, d = f32quant(x)
    a = (d.astype("f8") * D).astype("i8")
    assert np.array_equal(a / D, d)
    z = (a[..., None] * q).reshape(len(x), -1, 128)
    s = np.vstack([scales(t[n]) for n in ("gate", "up")]) if pair else scales(t["down"])
    rows, groups = s.shape
    scale = (s.astype("f8") * E).astype("i8")
    assert np.array_equal(scale / E, s)
    bound = int(abs(a).max()) * int(abs(scale).max()) * 127 * groups * 128
    if bound >= 2**63:
        raise OverflowError("Use a wider accumulator")
    exact = np.zeros((len(x), rows), dtype="i8")
    terms = np.empty((len(x), rows, groups), dtype="i8")
    width = optimal_widths()[1]
    count = 0
    fp = np.empty_like(terms, dtype="f4")
    for g in range(groups):
        if pair:
            w = group(t, g)
            dag = make((w, (8,) * 16, np.load(f"v5/all-{g:02d}.npy")), "pair", g)
        else:
            w = decode(t["down"][:, g, :])
            dag = plus(w, width, g)
        count += dag.next - 129
        terms[:, :, g] = dag.evaluate(z[:, g].T).reshape(rows, len(x)).T
        # Independent dense reference using the four activation blocks.
        raw = np.stack(
            [
                q[:, g, h].astype("i4") @ w[:, 32 * h : 32 * h + 32].astype("i4").T
                for h in range(4)
            ],
            axis=2,
        )
        original = (raw * a[:, g, None, :]).sum(2)
        np.testing.assert_array_equal(original, terms[:, :, g])
        exact += original * scale[:, g]
        fp[:, :, g] = (raw.astype("f4") * d[:, g, None, :]).sum(2) * s[:, g]
    flat, start, first, us = plan(scale)
    partial = np.add.reduceat(terms.reshape(len(x), -1)[:, flat], start, axis=1)
    result = np.add.reduceat(partial * us, first, axis=1)
    np.testing.assert_array_equal(result, exact)
    base_fp = fp.sum(2)
    result_fp = (result.astype("f8") / (D * E)).astype("f4")
    print(
        "gate+up" if pair else "down",
        "DAG additions",
        count,
        "exact_equal",
        True,
        "vs FP32 same input",
        rel(result_fp, base_fp),
        flush=True,
    )
    return result_fp, base_fp


def swiglu(y):
    g, u = np.split(y, 2, axis=1)
    return g / (1 + np.exp(-g)) * u


if __name__ == "__main__":
    t = tensors()
    buf = Path("signs.bin").read_bytes()
    if hashlib.sha256(buf).hexdigest() != Path("signs.sha256").read_text().split()[0]:
        raise ValueError("Bad signs")
    a, b = np.split(np.frombuffer(buf, dtype="<f4"), [5120])
    x = np.random.default_rng(1081).standard_normal((2, 5120)).astype("f4")
    y, y0 = project(t, rotate(x, a), True)
    h, h0 = rotate(swiglu(y), b), rotate(swiglu(y0), b)
    z, ref = project(t, np.concatenate([h, h0]), False)
    print(
        "MLP versus dense FP32 relative L2",
        *[rel(v, w) for v, w in zip(z[:2], ref[2:])],
    )
    print("output shape", z[:2].shape)
