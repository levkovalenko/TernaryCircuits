"""Audit saved costs and compare the two nested strategies. No NumPy needed."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def groups():
    return {(kind,g) for kind,n in [("pair",40),("down",136)] for g in range(n)}


def summarize(file, blocks):
    control = {}
    for r in load(HERE.parent / "v8" / "out" / file):
        key = (int(r["block"]), r["kind"], int(r["group"]))
        cost = int(r["ops"]),int(r["live"]),int(r["dictionary"])
        control[key] = min(cost,control.get(key,cost))
    trials = {}
    for r in load(OUT / file):
        key = (int(r["block"]), r["kind"], int(r["group"]))
        a = {k:int(v) for k,v in r.items() if k not in ("kind","plan_sha256")}
        assert control[key] == (a["v8"],a["live8"],a["dictionary"])
        assert a["depth"] == 7 and a["v8"]-a["ops"] == a["rows"]-a["atoms"]-a["paid"]
        assert a["rows"]>=2*a["atoms"] and len(bytes.fromhex(r["plan_sha256"]))==32
        assert (key,a["level"]) not in trials
        trials[key,a["level"]] = a
    assert len(trials) == 2*len(control) == len(blocks)*352
    for b in blocks:
        keys = [(b,k,g) for k,g in sorted(groups())]
        print(f"Block {b}")
        prev = None
        for level in (1,2):
            rows = [trials[key,level] for key in keys]
            total = lambda k: sum(r[k] for r in rows)
            before, after = total("v8"), total("ops")
            if prev is not None:
                assert all(x["ops"]<=y["ops"] and x["rows"]>=y["rows"]
                           for x,y in zip(rows,prev))
                print("extra from ±2",sum(y["ops"]-x["ops"] for x,y in zip(rows,prev)),
                      "groups improved",sum(x["ops"]<y["ops"] for x,y in zip(rows,prev)))
            print(f"±{level} {before:,} -> {after:,} saved {before-after:,} "
                  f"({100*(1-after/before):.4f}%) improved",
                  sum(x["ops"]<x["v8"] for x in rows))
            print("  rewrites",total("rows"),"words",total("atoms"),"paid residuals",total("paid"))
            print("  peak pairs and residuals",max(x["live8"] for x in rows),
                  "->",max(x["live"] for x in rows))
            print("  with inputs and dictionary",max(128+x["dictionary"]+x["live8"] for x in rows),
                  "->",max(128+x["dictionary"]+x["live"] for x in rows))
            prev = rows


def wide():
    rows = load(OUT / "wide.csv")
    assert len(rows)==352
    for d in (3,4):
        a = [r for r in rows if int(r["d"])==d]
        assert {(r["kind"],int(r["group"])) for r in a} == groups()
        for r in a:
            assert int(r["block"])==0
            assert int(r["hits"])-int(r["words"])==int(r["free_residual"])>=int(r["paid_residual"])
        print(f"±{d} isolated-coordinate relaxation (block 0) upper bounds",
              "free residual",sum(int(r["free_residual"]) for r in a),
              "paid residual",sum(int(r["paid_residual"]) for r in a))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    summarize("block0.csv",[0])
    summarize("holdout.csv",[31,63])
    wide()
