"""Audit CSV accounting independently of the search libraries."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE/"out"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report():
    small = read(OUT/"small.csv")
    assert len(small)==15
    for name in ("uniform","pair","down"):
        rows = [r for r in small if r["sample"]==name]
        assert [int(r["p"]) for r in rows]==list(range(1,6))
        assert all(int(r["free"])<=int(r["ops"]) for r in rows)
        print(name,"(p=1..5)",*(r["ops"] for r in rows),"free",*(r["free"] for r in rows))
    for name,blocks in [("block0",[0]),("holdout",[31,63])]:
        v10 = {(int(r["block"]),r["kind"],int(r["group"])):int(r["ops"])
               for r in read(HERE.parent/f"v10/out/{name}.csv") if r["level"]=="2"}
        raw = read(OUT/f"{name}.csv")
        local = read(OUT/f"local-{name}.csv")
        keys = {(b,t,g) for b in blocks for t,n in (("pair",40),("down",136))
                for g in range(n)}
        assert v10.keys()==keys and len(raw)==len(keys) and len(local)==len(keys)*9
        seen = set()
        for r in raw+local:
            key = int(r["block"]),r["kind"],int(r["group"])
            m,ops,terms,built = (int(r[t]) for t in ("rows","ops","terms","built"))
            assert key in keys and m==(34816 if key[1]=="pair" else 5120)
            assert terms-m+built==ops
            k = int(r.get("width",0))
            assert 0<=k<=9 and (key,k) not in seen
            seen.add((key,k))
            if k:
                assert 1<=int(r["joint"])<=m
                n=(128+k-1)//k
                q,t=divmod(128,n)
                assert int(r["parts"])==n
                assert built==sum((3**a-1)//2-a for a in [q]*(n-t)+[q+1]*t)
            else:
                assert ops==v10[key] and max(int(r["distinct_parities"]),int(r["projections"]))<=terms<=128*int(r["bases"])
        for b in blocks:
            print("block",b,"width, gate+up, down, total, distinct joint choices (sum)")
            best=[]
            for k in range(1,10):
                selected = [r for r in local if int(r["block"])==b and int(r["width"])==k]
                total = [sum(int(r["ops"]) for r in selected if r["kind"]==t)
                         for t in ("pair","down")]
                best.append(total)
                print(k,*total,sum(total),sum(int(r["joint"]) for r in selected))
            print("best widths per projection",sum(map(min,zip(*best))))
            rows = [r for r in raw if int(r["block"])==b]
            print("packed ops",sum(int(r["ops"]) for r in rows))
            for t in ("pair","down"):
                sel = [r for r in rows if r["kind"]==t]
                counts = [int(r["bases"]) for r in sel]
                lower = [(max(int(r["distinct_parities"]),int(r["projections"]))+127)//128 for r in sel]
                print(t,"bases min/median/max",min(counts),median(counts),max(counts),
                      "median fixed-selector lower bound",median(lower),
                      "max rows",max(int(r["max_rows"]) for r in sel))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
