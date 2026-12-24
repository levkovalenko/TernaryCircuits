"""Reconcile local rewrites, compiled factor costs and v12 totals. Standard library."""
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
OUT=HERE/"out"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["block"]),row["kind"],int(row["group"])


def load(name,expected):
    rows=read(OUT/name)
    table={(*key(r),int(r["height"])):{k:int(v) for k,v in r.items()
           if k not in ("kind","sha256","widths")} | {"widths":list(map(int,r.get("widths","").split()))}
           for r in rows}
    assert len(table)==len(rows) and table.keys()==expected
    return table


def report(name,blocks):
    ref={key(r):int(r["ops"]) for r in read(EXP/"v10/out"/name) if r["level"]=="2"}
    for r in read(EXP/"v12/out"/("relabel-"+name)):
        assert ref[key(r)]==int(r["v10"])
        ref[key(r)]=int(r["ops"])
    expected={(b,k,g,h) for b in blocks for k,n in (("pair",40),("down",136))
              for g in range(n) for h in (7,8)}
    first,second,product=[load(s+name,expected) for s in ("","second-","product-")]
    footprint=load("refs-"+name,expected)
    for item in expected:
        a,b,p=first[item],second[item],product[item]
        assert a["baseline"]==p["baseline"]==ref[item[:3]]
        assert a["raw"]==b["first"] and b["raw"]==p["raw"]
        for s,before in [(a,"baseline"),(b,"first")]:
            four=s.get("four",0)
            assert s[before]-s["raw"]==s["two"]+s["three"]+four
            assert s["added"]+s["reuse"]==2*s["two"]+3*s["three"]+4*four
        assert p["raw"]-p["merged"]-p["dead"]==p["ops"]
        assert p["ops"]==p["nnz"]-sum(p["widths"])
        assert len(p["widths"])==p["stages"]
        assert p["widths"][-1]==(34816 if item[1]=="pair" else 5120)
        assert p["depth"]<=item[-1] and (p["over7"]==0)==(p["depth"]<=7)
        assert p["over7"]==b["over7"]
        f=footprint[item]
        assert f["initial"]+a["added"]+b["added"]-p["merged"]-p["dead"]==f["built"]
        assert f["base_refs"]==p["baseline"]+f["initial"]+p["widths"][-1]
        assert f["direct_refs"]==p["ops"]+f["built"]+p["widths"][-1]<=p["nnz"]
    for block in blocks:
        for h in (7,8):
            ids=[i for i in expected if i[0]==block and i[3]==h]
            def total(table,field):
                return sum(table[i][field] for i in ids)
            base=total(product,"baseline")
            cleaned=base-total(product,"baseline_merged")-total(product,"baseline_dead")
            cost=total(product,"ops")
            improved=sum(product[i]["ops"]<product[i]["baseline"] for i in ids)
            print(f"block={block} H={h} v12={base} v12_clean={cleaned} first={total(first,'raw')} "
                  f"second={total(second,'raw')} final={cost} saved={base-cost} "
                  f"relative={100*(base-cost)/base:.5f}% improved={improved}/{len(ids)}")
            print("  reductions",*(f"{k}={sum(total(t,k) for t in (first,second))}"
                  for k in ("two","three","added","reuse")),f"four={total(second,'four')}",
                  f"merged={total(product,'merged')} dead={total(product,'dead')}")
            over=total(product,"over7")
            output=sum(product[i]["widths"][-1] for i in ids)
            print(f"  nnz={total(product,'nnz')} peak_width={max(max(product[i]['widths'][:-1]) for i in ids)} "
                  f"over7={over}/{output} ({over*100/output:.3f}%)")
            print("  direct refs v12",total(footprint,"base_refs"),"v15",total(footprint,"direct_refs"))
            for k in ("pair","down"):
                sel=[product[i] for i in ids if i[1]==k]
                print(" ",k,"ops",sum(r["ops"] for r in sel),
                      "saved",sum(r["baseline"]-r["ops"] for r in sel),
                      "stage range",min(r["stages"] for r in sel),max(r["stages"] for r in sel))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report("block0.csv",[0])
    report("holdout.csv",[31,63])
