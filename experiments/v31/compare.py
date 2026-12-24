"""Recompute the live-node counts and isolated constructor timings from CSV."""
from pathlib import Path
import csv
import json
from statistics import median

root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

cones=read("out/cones.csv")
census=read("../v28/out/census.csv")
assert len(census)==len(cones)==401
for a,b in zip(cones,census):
    assert a["name"]==b["name"] and int(a["slices"])==16*int(b["groups"])
    assert all(int(a[k])>=int(a["output_bound"]) for k in ("bdd","aig","xag","lut3"))
def total(key):
    return sum(int(r[key]) for r in cones)
slices=total("slices")
bound=total("output_bound")
print("Unbundled one-bit evaluations, slices",slices,"sum of output bounds",bound)
for i,n in enumerate(["bdd","aig","xag","lut3"],28):
    stats=json.loads((root.parent/f"v{i}/out/logic.json").read_text())
    assert stats["distinct_outputs"]==6639
    full=slices*stats["gates"]
    live=total(n)
    print(f"{n:6} full={full} live={live} excess_over_bound={100*(live/bound-1):.3f}%")
print("16 octets x 3281 partial sums, microseconds, median [min, max]")
data=read("out/micro.csv")
assert len(data)==25 and len({r["checksum"] for r in data})==1
for name in ("arith8","bdd","aig","xag","lut3"):
    rows=[r for r in data if r["name"]==name]
    for key in ("position","round"):
        assert sorted(int(r[key]) for r in rows)==list(range(5))
    for key in ("busy_s","wall_s"):
        values=[1e6*float(r[key])/int(r["tables"]) for r in rows]
        print(f"{name:6} {key:6} {median(values):.3f} [{min(values):.3f}, {max(values):.3f}]")
