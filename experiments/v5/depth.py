"""Minimum depth assembly from a complete alphabet of chunk forms."""

import csv
from functools import lru_cache

import numpy as np

from prepare import decode, tensors


def optimal_widths(rows=5120, n=128):
    @lru_cache(None)
    def dp(i):
        if not i:
            return 0, ()
        return min(
            (dp(i - k)[0] + rows + (3**k - 1) // 2 - k, (k,) + dp(i - k)[1])
            for k in range(1, i + 1)
        )

    value, p = dp(n)
    return value - rows, p


def measure(w, p):
    # A full dictionary contains every nonzero signed subset up to sign.
    # A t-term form can be evaluated at depth ceil(log2 t). Capacity is 2^depth.
    starts = np.cumsum([0, *p[:-1]])
    nz = np.add.reduceat(w != 0, starts, axis=1, dtype="i2")
    sizes = np.array([0, 1, 2, 4, 4, 8, 8, 8, 8])[nz]
    deficit = np.maximum(0, sizes.sum(1) - 128)
    need = deficit.copy()
    # With one more leaf, t=5 saves 3, 6 saves 2, 3 saves 1;
    # 7 saves zero on its first split but one after the second.
    splits = np.zeros(len(w), dtype=int)
    for t, benefit in ((5, 3), (6, 2), (3, 1)):
        used = np.minimum((nz == t).sum(1), (need + benefit - 1) // benefit)
        splits += used
        need = np.maximum(0, need - used * benefit)
    if np.any(need > np.sum(nz == 7, axis=1)):
        raise ValueError("impossible depth")
    splits += 2 * need
    dictionary = sum((3**k - 1) // 2 - k for k in p)
    ops = dictionary + int(np.count_nonzero(nz)) - len(w)
    return (
        dictionary,
        ops,
        int((deficit > 0).sum()),
        int(splits.sum()),
        ops + int(splits.sum()),
        int(nz.sum(1).max()),
    )


def optimal_splits(counts, cap=128):
    # Independent DP. Each chunk may use k leaves of sizes up to their capacities.
    @lru_cache(None)
    def options(t):
        if t == 0:
            return {0: 0}
        out = {1: 1 << (t - 1).bit_length()}
        for i in range(1, t):
            for k, v in options(t - i).items():
                out[k + 1] = min(out.get(k + 1, 100), v + (1 << (i - 1).bit_length()))
        return out

    state = {0: 0}
    for t in counts:
        nxt = {}
        for cost, space in state.items():
            for n, v in options(int(t)).items():
                c = cost + max(n - 1, 0)
                if space + v <= cap:
                    nxt[c] = min(nxt.get(c, cap + 1), space + v)
        state = nxt
    return min(state)


if __name__ == "__main__":
    raw = tensors()["down"]
    best, p = optimal_widths()
    print(best, p)
    with open("results/down.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "width",
                "dictionary",
                "ops",
                "need_split",
                "splits",
                "depth7_ops",
                "max_support",
            ]
        )
        for g in range(136):
            w = decode(raw[:, g, :])
            for name, part in [("8", (8,) * 16), ("mixed", p)]:
                writer.writerow((g, name, *measure(w, part)))
            nz = np.add.reduceat(w != 0, np.cumsum([0, *p[:-1]]), axis=1, dtype="i2")
            costs = np.array([0, 1, 2, 4, 4, 8, 8, 8, 8])[nz].sum(1)
            for i in (0, np.argmax(costs)):
                assert optimal_splits(nz[i]) == measure(w[i : i + 1], p)[3]
