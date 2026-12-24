"""Reproduce the full matrix experiment, group by group."""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bonsai import decode, load
from tree import baseline, build, optimize


def run_group(task):
    index, directory, save_all = task
    w, scales = decode(load()[:, index])
    if not (np.isfinite(scales).all() and (scales != 0).all()):
        raise ValueError("Nonfinite or zero scales")
    base = baseline(w)
    balanced = build(w).size
    start = time.monotonic()
    costs, split = optimize(w)
    graph = build(w, split)
    seconds = time.monotonic() - start
    if graph.size != costs[0, -1]:
        raise ArithmeticError("Cost and DAG differ")
    # Full matrix equivalence. Every intermediate uses each variable at most once.
    actual = graph.evaluate(np.eye(w.shape[1], dtype=np.int16))
    np.testing.assert_array_equal(actual, w)
    if index == 0 or save_all:
        graph.save(directory / f"group{index:02}.npz", scale=scales, split=split)
    row = {
        "group": index,
        "zeros": int((w == 0).sum()),
        "independent": base,
        "balanced": balanced,
        "ordered": graph.size,
        "saved_over_balanced": balanced - graph.size,
        "verified_coefficients": w.size,
        "search_and_build_seconds": round(seconds, 3),
    }
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    load()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(
            pool.map(run_group, [(i, args.out, args.save_all) for i in range(40)])
        )
    with (args.out / "groups.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print({key: sum(r[key] for r in rows) for key in list(rows[0])[1:-1]})
