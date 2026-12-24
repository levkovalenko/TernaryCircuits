import csv

import numpy as np

from discover import problem
from prepare import tensors
from synth import certify, synth


def plus(w, p, g, mode="edges"):
    with np.load(f"plus/down-{g:03d}.npz") as f:
        return synth(w, p, f["pairs"], f[mode], require_disjoint=(mode == "control"))


def run(g):
    w, p, _ = problem(raw, False, g)
    rows = []
    for mode in ("edges", "control"):
        dag = plus(w, p, g, mode)
        depth = certify(dag, w)
        rows.append(
            (
                g,
                mode,
                dag.base,
                dag.dictionary,
                dag.pair_reuse,
                dag.cancellations,
                dag.next - 129,
                depth,
            )
        )
    return rows


if __name__ == "__main__":
    import multiprocessing
    import sys

    raw = tensors()
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 2
        ) as pool,
        open("out/pluscheck.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "mode",
                "base",
                "dictionary",
                "pair_reuse",
                "neutralized",
                "ops",
                "depth",
            ]
        )
        for record in pool.imap(run, range(136)):
            writer.writerows(record)
            f.flush()
