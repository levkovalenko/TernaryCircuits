"""Generate executable signed DAGs, certify coefficients and compute schedule bounds."""

import numpy as np

from prepare import group, tensors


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


def synthesize(w, plan, aligned=False):
    m = len(w)
    circuit = Circuit()
    refs = w * np.arange(1, 129, dtype="i4")
    for _ in range(3):
        refs = circuit.add(refs[:, ::2], refs[:, 1::2], share=True)
    dictionary = circuit.next - 129
    # Allocate each repeated pair a pair of adjacent slots. Fill the rest with
    # singleton terms and zeros. This preserves a complete depth-4 final tree.
    ids, i, j, r = plan.astype("i4").T
    width = 4 if aligned else 16
    if not ((i < j) & (j < 16) & (r < m) & (i // width == j // width)).all():
        raise ValueError("indices")
    rank = np.full((m, 16), 1000000, dtype="i4")
    rank[r, i] = ids * 2
    rank[r, j] = ids * 2 + 1
    if np.count_nonzero(rank != 1000000) != 2 * len(r):
        raise ValueError("overlap")
    where = rank.reshape(m, -1, width).argsort(axis=2, kind="stable")
    arranged = np.take_along_axis(refs.reshape(m, -1, width), where, axis=2).reshape(
        m, 16
    )
    a, b = arranged[:, ::2], arranged[:, 1::2]
    assigned = (
        np.take_along_axis(rank.reshape(m, -1, width), where, axis=2).reshape(m, 16)[
            :, ::2
        ]
        < 1000000
    )
    if np.any((a[assigned] == 0) | (b[assigned] == 0)):
        raise ValueError("matching zeros")
    # Exact CSE at pair level. Unassigned slots cannot create an additional
    # repeated pair at optimum. The saving is independently checked below.
    refs = circuit.add(a, b, share=True)
    saving = len(r) - len(np.unique(ids))
    if (np.count_nonzero((a != 0) & (b != 0)) - len(circuit.layers[3])) != saving:
        raise AssertionError("pair objective")
    # Intervals count repeated nodes required by a streaming evaluation.
    keys = abs(refs[assigned])
    rows = np.nonzero(assigned)[0]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if len(counts) != len(np.unique(ids)) or np.any(counts < 2):
        raise AssertionError("shared nodes")
    first = np.full(len(counts), m, dtype=int)
    last = np.zeros_like(first)
    np.minimum.at(first, inv, rows)
    np.maximum.at(last, inv, rows)
    live = np.cumsum(
        np.bincount(first, minlength=m + 1) - np.bincount(last + 1, minlength=m + 1)
    )
    while refs.shape[1] > (4 if aligned else 1):
        refs = circuit.add(refs[:, ::2], refs[:, 1::2])
    circuit.out = refs
    # Includes the 128 inputs, the entire dictionary, live pairs and 16 scratch
    # values reused in-place. Does not include the output stream or graph indices.
    circuit.peak_bound = 128 + dictionary + int(live.max()) + 16
    circuit.dictionary = dictionary
    circuit.saving = saving
    return circuit


def verify(g):
    w = group(t, g)
    rows = []
    for mode in ("all", "q32"):
        plan = np.load(f"plans/{mode}-{g:02d}.npy")
        dag = synthesize(w, plan, mode == "q32")
        depth = dag.depths()
        # At every node supports of the two operands are disjoint, coefficients
        # stay in {-1,0,1}. Test every input basis direction in batches.
        eye = np.eye(128, dtype="i2")
        parts = dag.out.shape[1]
        for j in range(0, 128, 16):
            y = dag.evaluate(eye[:, j : j + 16])
            target = np.zeros_like(y)
            target[:, j // (128 // parts)] = w[:, j : j + 16]
            np.testing.assert_array_equal(y, target)
        support = np.count_nonzero(w.reshape(len(w), parts, -1), axis=2)
        lower = int(np.ceil(np.log2(support.max())))
        assert lower == depth.max()
        ops = dag.next - 129
        assert (
            ops
            == dag.dictionary
            + np.count_nonzero(np.any(w.reshape(len(w), 16, 8), axis=2))
            - np.count_nonzero(support)
            - dag.saving
        )
        rows.append(
            (
                g,
                mode,
                dag.dictionary,
                dag.saving,
                ops,
                depth.max(),
                lower,
                dag.peak_bound,
                support.min(),
                support.max(),
                int(np.maximum(0, support - 1).sum()),
            )
        )
    return rows


if __name__ == "__main__":
    import csv
    import multiprocessing
    import sys

    t = tensors()
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 2
        ) as p,
        open("results/check.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "mode",
                "dictionary",
                "saving",
                "ops",
                "depth",
                "lower_depth",
                "stream_bound",
                "min_support",
                "max_support",
                "naive",
            ]
        )
        for result in p.imap(verify, range(40)):
            writer.writerows(result)
            f.flush()
