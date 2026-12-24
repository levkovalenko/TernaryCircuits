"""Aggregate lower bounds for independent row reduction after one basis change."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


if __name__=="__main__":
    data = read(HERE/"bounds.csv")
    expected = {(b,t,g) for b in (0,31,63) for t,n in
                (("gate",40),("up",40),("down",136)) for g in range(n)}
    for r in data:
        expected.remove((int(r["block"]),r["kind"],int(r["group"])))
        values = [int(r[f"k{k}"]) for k in range(2,7)]
        if values!=sorted(values,reverse=True) or not 0<values[-1]<=values[0]<=int(r["m"]):
            raise ValueError(r)
    if expected:
        raise ValueError("Incomplete coverage")
    print("block kind rows k2 k3 k4 k5 k6 (minimum total row additions)")
    for b in (0,31,63):
        for kind in ("gate","up","down","all"):
            rows = [r for r in data if int(r["block"])==b and kind in ("all",r["kind"])]
            m = sum(int(r["m"]) for r in rows)
            print(b,kind,m,*(sum(128*int(r[f"k{k}"]) for r in rows)-m for k in range(2,7)))
