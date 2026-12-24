"""Small v6 ablation with one additional level and frozen ordinary pairs."""
import csv
from contextlib import chdir

import numpy as np

from experiment import OLD, problem, synth, tensors
from discover import solve


def compare():
    data = tensors()
    for kind, step in [("pair", 10), ("down", 34)]:
        for g in range(0, 4*step, step):
            pair = kind == "pair"
            w, p, pre = problem(data, pair, g)
            folder = "plans" if pair else "plus"
            with np.load(f"{folder}/{kind}-{g:03d}.npz") as f:
                if not pair:
                    pre = f["pairs"]
                old = synth(w, p, pre, f["edges"])
            edges, _, _ = solve(w, p, pre, mode=3, budget=256)
            new = synth(w, p, pre, edges, limit=8)
            assert old.depths().max() == 7 and new.depths().max() == 8
            for i in range(0, 128, 32):
                inputs = np.eye(128, dtype="i2")[:, i:i+32]
                np.testing.assert_array_equal(new.evaluate(inputs), w[:, i:i+32])
            yield kind, g, old.next-129, new.next-129


if __name__ == "__main__":
    with chdir(OLD):
        rows = list(compare())
    with open("out/pilot.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kind", "group", "depth7", "depth8"])
        writer.writerows(rows)
