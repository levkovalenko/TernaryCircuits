"""Recompute the aggregate table from checked-in CSVs without native libraries."""
from collections import defaultdict
import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


def summarize(name, blocks):
    rows = defaultdict(dict)
    with (OUT.parent.parent / "v10/out" / name).open() as f:
        baseline = {(int(r["block"]),r["kind"],int(r["group"])): int(r["ops"])
                    for r in csv.DictReader(f) if r["level"]=="2"}
    with (OUT / name).open() as f:
        for r in csv.DictReader(f):
            b,k,g = int(r["block"]),r["kind"],int(r["group"])
            m,p = r["method"],r["policy"]
            budget,perm,peak,extra,ops = (int(r[t]) for t in
                                         ("budget","permanent","peak","extra","ops"))
            assert perm<=peak<=budget and extra>=0 and ops==baseline[b,k,g]+extra
            assert p!="keep" or (extra==0 and peak==budget)
            assert not p.startswith("cap") or budget==int(p[3:])
            group = rows[b,m,p]
            assert (k,g) not in group
            group[k,g] = peak,ops,extra,budget,perm
    assert len(rows)==26*len(blocks)
    expected = {(k,i) for k,n in (("pair",40),("down",136)) for i in range(n)}
    for b in blocks:
        orig = rows[b,"original","keep"]
        part = rows[b,"partition","keep"]
        for (block,m,p),group in rows.items():
            if block!=b:
                continue
            assert group.keys()==expected
            for key,(_,_,extra,limit,perm) in group.items():
                assert perm==orig[key][4]
                if limit>=rows[b,m,"keep"][key][0]:
                    assert extra==0
        for kind in ("pair","down"):
            keys = [k for k in expected if k[0]==kind]
            print(b,kind,"improved",sum(part[k][0]<orig[k][0] for k in keys),
                  "/",len(keys),"peak",max(orig[k][0] for k in keys),
                  "->",max(part[k][0] for k in keys))
        for m in ("original","partition"):
            keys = [p for block,method,p in rows if block==b and method==m]
            for key in expected:
                curve = sorted((rows[b,m,p][key][3],rows[b,m,p][key][2]) for p in keys)
                assert all(a[1]>=c[1] for a,c in zip(curve,curve[1:]))
            for p in keys:
                group = rows[b,m,p].values()
                peak,ops,extra,_,_ = zip(*group)
                print(b,m,p,max(peak),sum(ops),sum(extra),
                      f"{100*sum(extra)/(sum(ops)-sum(extra)):.4f}%")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print("block method policy peak ops extra overhead")
    summarize("block0.csv",[0])
    summarize("holdout.csv",[31,63])
