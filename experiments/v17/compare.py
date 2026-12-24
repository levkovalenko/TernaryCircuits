"""Verify matching inputs and measure drift on all logits of the first measured run."""
from pathlib import Path
import csv
import re
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/"cache"
OUT = HERE/"out"
MODES = ("stock", "pq", "circuit", "vnni")


def logits(mode, pos):
    y = np.fromfile(CACHE/f"{mode}-{pos}.bin", dtype="<f4")
    assert y.shape == (248320,) and np.isfinite(y).all()
    return y.astype("f8")


def compare():
    with (OUT/"logits.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("baseline variant pos top_base top_variant rmse max_abs cosine top10_common".split())
        for base, mode in (("stock", "pq"), ("stock", "vnni"), ("stock", "circuit"),
                           ("pq", "vnni"), ("vnni", "circuit")):
            for i in range(7):
                x,y = logits(base, i), logits(mode, i)
                p = set(np.argpartition(x,-10)[-10:])
                q = set(np.argpartition(y,-10)[-10:])
                writer.writerow([base,mode,i,x.argmax(),y.argmax(),np.sqrt(np.mean((x-y)**2)),
                                 max(abs(x-y)), x@y/(np.linalg.norm(x)*np.linalg.norm(y)),len(p&q)])
    with (OUT/"load.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode","seconds"])
        for mode in MODES:
            log = (CACHE/f"{mode}.log").read_text()
            t = re.findall(r"TCLOAD "+mode+r" ([0-9.]+)",log)
            assert len(t)==1
            writer.writerow([mode,t[0]])


if __name__ == "__main__":
    compare()
