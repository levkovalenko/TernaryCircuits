"""Fit partition count on group 0 only, freeze before measuring 1..39."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bonsai import decode, load
from flexible import flexible


def run(task):
    i, p, save = task
    w, s = decode(load()[:, i])
    g, initial, pairs = flexible(w, p)
    np.testing.assert_array_equal(g.evaluate(np.eye(128, dtype=np.int16)), w)
    if save:
        g.save(Path(f"results/best{i:02}.npz"), scale=s)
    return {
        "group": i,
        "parts": p,
        "subtrees": initial,
        "reused_pairs": pairs,
        "additions": g.size,
        "verified": w.size,
    }


def report(name, rows):
    with open("results/" + name + ".csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(name, sum(row["additions"] for row in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-all", action="store_true")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    load()
    with ProcessPoolExecutor(max_workers=4) as pool:
        tuning = list(
            pool.map(
                run,
                [(0, p, False) for p in (16, 17, 18, 19, 20, 22, 24, 26, 28, 30, 32)],
            )
        )
        report("tuning", tuning)
        p = min(tuning, key=lambda x: x["additions"])["parts"]
        print("chosen", p, flush=True)
        rows = list(pool.map(run, [(i, p, args.save_all or i == 0) for i in range(40)]))
        report("pairs", rows)
