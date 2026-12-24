import csv
import sys
from pathlib import Path

import numpy as np


def stats(paths):
    rows = []
    for path in paths:
        with Path(path).open() as f:
            rows.extend(list(csv.DictReader(f)))
    for batch in ["1", "32"]:
        for n in ["17408", "34816"]:
            observed = {}
            for r in rows:
                if r["batch"] != batch or r["rows"] != n:
                    continue
                key = (r["seed"], int(r["round"]))
                row = observed.setdefault(key, {})
                if r["method"] in row:
                    raise ValueError("Duplicate iteration")
                row[r["method"]] = float(r["us"]) / 1000
                if row.setdefault("checksum", r["checksum"]) != r["checksum"]:
                    raise ValueError("Mismatched outputs")
            if not observed:
                continue
            methods = sorted(
                set.union(*[set(r) - {"checksum"} for r in observed.values()])
            )
            values = {
                name: np.array([r[name] for r in observed.values()]) for name in methods
            }
            ref = min(
                (k for k in methods if k.startswith("vnni")),
                key=lambda k: np.median(values[k]),
            )
            print(
                "batch", batch, "outputs", n, "rounds", len(observed), "reference", ref
            )
            base = values[ref]
            for k, v in values.items():
                lo, med, hi = np.percentile(v, [10, 50, 90])
                print(
                    f"{k:<10} {lo:8.3f} {med:8.3f} {hi:8.3f}  {np.median(base) / med:.3f}x    {sum(v < base)}/{len(base)}"
                )


if __name__ == "__main__":
    stats(sys.argv[1:])
