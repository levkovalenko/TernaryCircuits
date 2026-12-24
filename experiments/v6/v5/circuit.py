"""Generate executable signed DAGs, certify coefficients and compute schedule bounds."""

import numpy as np


class Circuit:
    def __init__(self):
        self.layers = []
        self.next = 129

    def add(self, left, right, share=False):
        result = left + right
        mask = (left != 0) & (right != 0)
        a, b = left[mask], right[mask]
        if share:
            sign = np.sign(a)
            key = abs(a).astype("i8") * (2 * self.next + 1) + b * sign
            _, p, ids = np.unique(key, return_index=True, return_inverse=True)
            data = np.column_stack([a[p] * sign[p], b[p] * sign[p]])
            result[mask] = sign * (self.next + ids)
        else:
            data = np.column_stack([a, b])
            result[mask] = self.next + np.arange(len(data))
        self.layers.append(data.astype("i4"))
        self.next += len(data)
        return result

    def evaluate(self, x):
        # x shape [128,batch]. Choose a dtype with sufficient intermediate range.
        z = np.empty((self.next, x.shape[1]), dtype=x.dtype)
        z[0] = 0
        z[1:129] = x
        k = 129
        for pairs in self.layers:
            a, b = pairs.T
            z[k : k + len(a)] = (
                z[abs(a)] * np.sign(a).astype(x.dtype)[:, None]
                + z[abs(b)] * np.sign(b).astype(x.dtype)[:, None]
            )
            k += len(a)
        return z[abs(self.out)] * np.sign(self.out).astype(x.dtype)[..., None]

    def depths(self):
        z = np.zeros(self.next, dtype="i2")
        k = 129
        for pairs in self.layers:
            if len(pairs) and abs(pairs).max() >= k:
                raise AssertionError("DAG order")
            z[k : k + len(pairs)] = 1 + z[abs(pairs)].max(1)
            k += len(pairs)
        return z[abs(self.out)]
