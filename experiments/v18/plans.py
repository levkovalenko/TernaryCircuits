"""Balanced segment lengths minimize both the number of additions and table area."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"out"
INVENTORY = HERE.parent/"v17"/"out"/"matrices.csv"


def balanced(s):
    k, r = divmod(32, s)
    return (k,)*(s-r)+(k+1,)*r


def entries(parts):
    return sum((3**k+1)//2 for k in parts)


def operations(m, parts):
    # Four Q8_0 dots, followed by three additions across activation scales.
    return 4*(entries(parts)-len(parts)-32 + m*(len(parts)-1)) + 3*m


def best(m, limit):
    feasible = [balanced(s) for s in range(4,33) if 8*entries(balanced(s)) <= limit]
    return min(feasible, key=lambda p:(operations(m,p),len(p)))


def plan(rows, compact):
    p = best(rows,32768 if compact else 1<<30)
    # Interleave the 7s and 6s so 13 trits fit in each of two 21-bit fields.
    return (6,7,6,7,6) if len(p)==5 else p


def report():
    with INVENTORY.open() as f:
        matrices=list(csv.DictReader(f))
    assert len(matrices)==401
    counts=[(int(r["rows"]),int(r["groups"])) for r in matrices]
    for cap in (2048,4096,8192,16384,32768,65536,131072):
        adds=refs=peak=0
        selected={}
        for m,g in counts:
            p=best(m,cap)
            selected[m]=len(p)
            adds+=operations(m,p)*g
            refs+=4*len(p)*m*g
            peak=max(peak,8*entries(p))
        print(f"limit={cap} peak={peak} adds={adds} reads={refs} segments={sorted(selected.items())}")
    assert adds==3886680064
    for compact in (True,False):
        adds=reads=peak=0
        for m,g in counts:
            p=plan(m,compact)
            assert len(p) in (4,5,6)
            adds+=operations(m,p)*g
            reads+=4*len(p)*m*g
            peak=max(peak,8*entries(p))
        print(f"compact={compact} peak={peak} adds={adds} reads={reads} "
              f"packed_with_scales={sum(28*m*g for m,g in counts)}")
    assert sum(operations(m,balanced(4 if m>=6144 else 6))*g for m,g in counts)==4058936320
    with (OUT/"geometry.csv").open() as f:
        records=list(csv.DictReader(f))
    assert len(records)==2112
    assert {(int(r['block']),r['kind'],int(r['group']),int(r['q8'])) for r in records}=={
        (b,k,g,h) for b in (0,31,63) for k,n in (("pair",40),("down",136))
        for g in range(n) for h in range(4)}
    for b in (0,31,63):
        rows=[r for r in records if int(r["block"])==b]
        n=sum(int(r["rows"]) for r in rows)
        assert n==8355840
        cost=sum(int(r["lower"]) for r in rows)
        near=sum(int(r["at_most_5"]) for r in rows)
        assert sum(int(r["nnz"]) for r in rows)==sum(int(r["nnz"]) for r in matrices
              if r["name"].startswith(f"blk.{b}.ffn_"))
        print(f"block={b} rows={n} lower={cost} with_scale_adds={cost+3*n//4} near={near}")
    for kind in ("pair","down"):
        rows=[r for r in records if r["kind"]==kind]
        print(kind, "mean_floor=%.5f"%(sum(int(r["lower"]) for r in rows)/sum(int(r["rows"]) for r in rows)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
