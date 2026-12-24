"""Minimum number of shared binary sums within one ordered interval tree."""

from dataclasses import dataclass

import numpy as np


def optimize(w):
    """Return exact costs and best splits in the interval-tree family.

    For each interval, keep one representative of each nonzero pattern up to
    sign. A representative costs one local addition iff both children are
    nonempty. Every child pattern is needed, regardless of parent deduplication.
    """
    m, n = w.shape
    if not m or not n or not np.isin(w, [-1, 0, 1]).all():
        raise ValueError("Expected a nonempty ternary matrix")
    nz = np.zeros((n, n + 1), dtype=np.int64)
    end = np.arange(n + 1)
    cost = np.zeros_like(nz)
    split = np.zeros_like(nz)
    for i in reversed(range(n)):
        ids = np.zeros(m, dtype=np.int64)
        # Keep a canonical orientation for the next extension.
        orientation = np.zeros(m, dtype=np.int8)
        unique_rows = False
        for j in range(i + 1, n + 1):
            t = w[:, j - 1]
            orientation = np.where(orientation == 0, t, orientation)
            nz[i, j] = np.count_nonzero(orientation)
            k = end[i + 1 : j]
            if not unique_rows:
                keys = ids * 3 + t * orientation
                if j - i <= 11:
                    ids = keys
                    used = np.flatnonzero(np.bincount(keys))
                    unique_rows = len(used) == m
                    if j == i + 1:
                        continue
                    if not unique_rows:
                        # Canonical balanced ternary: first digit positive.
                        # All-zero suffixes correspond to divisibility by 3**r.
                        positive = used[used > 0]
                        hist = np.zeros(j - i + 1, dtype=int)
                        v = positive
                        for r in range(1, j - i):
                            v = v[v % 3 == 0] // 3
                            hist[r] = v.size
                        # A zero prefix of k-i digits leaves at most j-k trits.
                        prefix = np.searchsorted(
                            positive, (3 ** (j - k) - 1) // 2, side="right"
                        )
                        local = positive.size - prefix - hist[j - k]
                else:
                    # Rank compression keeps the keys bounded even for long intervals.
                    used, reps, inverse = np.unique(
                        keys, return_index=True, return_inverse=True
                    )
                    ids = inverse + int(used[0] != 0)
                    unique_rows = len(used) == m
                    if not unique_rows:
                        active = w[reps, i:j] != 0
                        active = active[active.any(axis=1)]
                        first = np.bincount(active.argmax(1), minlength=j - i)
                        last = np.bincount(active[:, ::-1].argmax(1), minlength=j - i)
                        local = (
                            first.cumsum()[k - i - 1]
                            + last.cumsum()[j - k - 1]
                            - len(active)
                        )
            if j == i + 1:
                continue
            if unique_rows:
                local = nz[i, k] + nz[k, j] - nz[i, j]
            choices = cost[i, k] + cost[k, j] + local
            best = int(choices.argmin())
            cost[i, j] = choices[best]
            split[i, j] = k[best]
    return cost, split


@dataclass
class Graph:
    n: int
    layers: list[np.ndarray]
    outputs: np.ndarray

    @property
    def size(self):
        return sum(map(len, self.layers))

    def save(self, path, **extra):
        np.savez_compressed(
            path,
            n=self.n,
            outputs=self.outputs,
            lengths=[len(x) for x in self.layers],
            ops=np.vstack(self.layers) if self.layers else np.empty((0, 2), np.int32),
            **extra,
        )

    def evaluate(self, x):
        """Columns of x can be independent inputs, including an identity matrix."""
        slots = np.zeros((self.size + self.n + 1, *x.shape[1:]), dtype=x.dtype)
        slots[1 : self.n + 1] = x
        pos = self.n + 1

        def take(ref):
            if np.any(np.abs(ref) >= pos):
                raise ValueError("Forward reference")
            signs = np.sign(ref).astype(x.dtype).reshape((-1,) + (1,) * (x.ndim - 1))
            return slots[np.abs(ref)] * signs

        for layer in self.layers:
            slots[pos : pos + len(layer)] = take(layer[:, 0]) + take(layer[:, 1])
            pos += len(layer)
        return take(self.outputs)


def build(w, split=None):
    """Generate an executable signed DAG. ID 0 = zero. Negative IDs flip sign."""
    _m, n = w.shape
    layers = []
    offset = n + 1

    def visit(i, j):
        nonlocal offset
        if j == i + 1:
            return w[:, i].astype(np.int32) * (i + 1)
        k = int(split[i, j]) if split is not None else (i + j) // 2
        a, b = visit(i, k), visit(k, j)
        active = (a != 0) & (b != 0)
        out = a + b
        if active.any():
            u, v = a[active], b[active]
            sign = np.sign(u)
            pairs = np.column_stack((u * sign, v * sign))
            keys = pairs[:, 0].astype(np.int64) * (2 * offset + 1) + pairs[:, 1]
            _, reps, inverse = np.unique(keys, return_index=True, return_inverse=True)
            layers.append(pairs[reps])
            out[active] = sign * (offset + inverse)
            offset += len(reps)
        return out

    outputs = visit(0, n)
    return Graph(n, layers, outputs)


def baseline(w):
    return int(np.maximum(0, np.count_nonzero(w, axis=1) - 1).sum())
