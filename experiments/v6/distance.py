"""Find short whole-row corrections up to sign, without sampling pairs."""

import csv

import numpy as np

from prepare import decode, group, tensors


def nearby(w):
    # Hamming distance <=3 means equality on at least one of four disjoint pieces.
    # Absolute balanced ternary code maps a chunk and its negative to the same ID.
    m = len(w)
    keys = abs(w.reshape(m, 4, 32).astype("i8") @ (3 ** np.arange(32, dtype="i8")))
    hits = 0
    for k in range(4):
        col = keys[:, k]
        order = np.argsort(col)
        a = col[order]
        hits += np.count_nonzero(a[1:] == a[:-1])
    return hits


if __name__ == "__main__":
    data = tensors()
    with open("out/distance.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "group", "adjacent_equal_keys"])
        for kind, n in [("pair", 40), ("down", 136)]:
            for g in range(n):
                w = group(data, g) if kind == "pair" else decode(data[kind][:, g, :])
                writer.writerow((kind, g, nearby(w)))
