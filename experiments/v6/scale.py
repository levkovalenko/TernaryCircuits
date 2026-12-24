"""Dyadic lifting of Q8_0 and grouping repeated weight scales. NumPy only."""

import numpy as np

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
