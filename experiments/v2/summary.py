"""Recompute the aggregate statistics, verify round completeness and checksums."""

import csv
from pathlib import Path

import numpy as np


def summarize(rows, baseline):
    methods = sorted(set(r["method"] for r in rows))
    rounds = sorted(set(int(r["round"]) for r in rows))
    assert rounds == list(range(51))
    times = {k: [] for k in methods}
    for i in rounds:
        runs = [r for r in rows if int(r["round"]) == i]
        assert sorted(r["method"] for r in runs) == methods
        assert len(set(r["checksum"] for r in runs)) == 1
        for r in runs:
            times[r["method"]].append(float(r["microseconds"]))
    print("method   P10 / median / P90 (us)    time vs", baseline, "  wins")
    for k in methods:
        q = np.percentile(times[k], [10, 50, 90])
        print(
            k,
            q,
            round(q[1] / np.median(times[baseline]), 4),
            int(np.sum(np.array(times[k]) < times[baseline])),
        )


def read(name):
    with (Path("v2") / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    for name in ["hot", "bench", "batch"]:
        print(name)
        summarize(read(name), "q2x8" if name == "batch" else "q2")
    for b in ["1", "32"]:
        print("full", b)
        summarize(
            [r for r in read("full") if r["batch"] == b], "q2x8" if b == "32" else "q2"
        )
    groups = read("joint")
    assert len(groups) == 40 and all(
        int(r["gate"]) + int(r["up"]) - int(r["joint"]) == int(r["saved"])
        for r in groups
    )
    for subset in [groups, groups[1:]]:
        print(
            len(subset),
            "groups",
            {
                k: sum(int(r[k]) for r in subset)
                for k in ("gate", "up", "joint", "saved")
            },
        )
