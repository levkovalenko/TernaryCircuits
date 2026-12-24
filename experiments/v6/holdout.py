"""Re-run the same synthesis including new pairs in two other complete MLPs."""

import csv
import hashlib
import multiprocessing
import sys
from pathlib import Path

import numpy as np

from discover import solve
from greedy import greedy
from prepare import decode, group
from synth import certify, synth
from v5.depth import optimal_widths


def load_all():
    tt = {31: {}, 63: {}}
    for line in Path("testdata.sha256").read_text().splitlines():
        checksum, name = line.split()
        with open(name, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == checksum
        b, kind = Path(name).stem.split("-")
        dims = (5120, 136, 28) if kind == "down" else (17408, 40, 28)
        tt[int(b)][kind] = np.memmap(name, mode="r", dtype="u1", shape=dims)
    return tt


def trial(item):
    block, kind, g = item
    data = weights[block]
    if kind == "pair":
        w = group(data, g)
        p = (8,) * 16
    else:
        w = decode(data["down"][:, g, :])
        p = optimal_widths()[1]
    pre = greedy(w, p)
    edges, control, stats = solve(w, p, pre)
    dag = synth(w, p, pre, edges)
    assert dag.cancellations == stats[3]
    depth = certify(dag, w)
    new = dag.next - 129
    assert new <= dag.base - len(edges)
    # The control uses exactly the same pre-pairs, with no overlapping terms in its middle chunk.
    # Count without building in this secondary set. No other sharing is assumed.
    return (
        block,
        kind,
        g,
        dag.base,
        dag.base - len(control),
        new,
        depth,
        len(edges),
        stats[2],
        stats[3],
    )


if __name__ == "__main__":
    weights = load_all()
    todo = [
        (b, k, g)
        for k, n in [("pair", 40), ("down", 136)]
        for g in range(n)
        for b in (31, 63)
    ]
    with (
        multiprocessing.get_context("fork").Pool(
            int(sys.argv[1]) if len(sys.argv) > 1 else 3
        ) as pool,
        open("out/holdout.csv", "w") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "block",
                "kind",
                "group",
                "base",
                "no_cancel_upper",
                "v6",
                "depth",
                "selected",
                "cancelling_used",
                "neutralized",
            ]
        )
        for row in pool.imap(trial, todo):
            writer.writerow(row)
            f.flush()
