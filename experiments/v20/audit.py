"""Audit fusion and the lower bound from pinned CSVs without model downloads."""
import csv
from collections import defaultdict, Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v18"))
from plans import INVENTORY, OUT, plan, entries, operations

FAMILIES={
    "ffn": {"ffn_up":17408,"ffn_gate":17408},
    "linear": {"attn_qkv":10240,"attn_gate":6144},
    "qkv": {"attn_q":12288,"attn_k":1024,"attn_v":1024},
}


def bundles():
    group=defaultdict(dict)
    with INVENTORY.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({r["name"] for r in rows})==401
    for r in rows:
        path=r["name"].split(".")
        name=path[-2]
        block=int(path[1]) if len(path)==4 else -1
        family=next((k for k,v in FAMILIES.items() if name in v),name)
        group[block,family,int(r["groups"])][name]=int(r["rows"])
    assert Counter(k for b,k,g in group)==dict(ffn=64,linear=48,qkv=16,
        ffn_down=64,ssm_out=48,attn_output=16,output=1)
    for (b,k,g),sizes in group.items():
        if k in FAMILIES:
            assert sizes==FAMILIES[k] and g==40 and 0<=b<64
        else:
            assert len(sizes)==1
    return group


def stats(m,compact):
    p=plan(m,compact)
    return operations(m,p),4*len(p)*m,8*entries(p)


def fusion(compact):
    before=after=reads=peak=0
    saved=Counter()
    for (_,k,g),sizes in bundles().items():
        old=sum(stats(a,compact)[0] for a in sizes.values())
        new,count,size=stats(sum(sizes.values()),compact)
        saved[k]+=g*(old-new)
        before+=g*old
        after+=g*new
        reads+=g*count
        peak=max(peak,size)
    assert before==(4089106624 if compact else 3886680064)
    assert after==before-sum(saved.values())
    print(f"compact={compact} before={before} after={after} peak={peak} reads={reads} saved={1-after/before:.6%}")
    print({k:saved[k] for k in FAMILIES})
    return 40*stats(34816,compact)[0]+136*stats(5120,compact)[0]


def steiner():
    with (OUT/"geometry.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2112 and {(int(r["block"]),r["kind"],int(r["group"]),int(r["q8"])) for r in rows}=={
        (b,k,g,h) for b in (0,31,63) for k,n in (("pair",40),("down",136))
        for g in range(n) for h in range(4)}
    for b in (0,31,63):
        data=[r for r in rows if int(r["block"])==b]
        n=sum(int(r["rows"]) for r in data)
        assert n==8355840
        floor=sum((int(r["lower"])+1)//2 for r in data)
        print(f"block={b} steiner_floor={floor} with_scale_adds={floor+3*n//4}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(f"matrices=401 bundles={len(bundles())}")
    for compact in (True,False):
        print(f"MLP={fusion(compact)}")
    steiner()
