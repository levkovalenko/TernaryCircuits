"""Enumerate contiguous passes over four Q8 sums, allowing mixed partitions."""
from pathlib import Path
import sys
import itertools
from collections import Counter
from functools import lru_cache

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v20"))
from audit import bundles
from plans import balanced, entries


@lru_cache(None)
def options(m,cap,bits=16,uniform=False):
    # For exact integer partials, only the number of Q8s in the last pass
    # affects traffic. Each earlier Q8 is written once and read once.
    candidates={}
    for s in itertools.product((4,5,6),repeat=4):
        if uniform and len(set(s))>1:
            continue
        e=[entries(balanced(j)) for j in s]
        adds=sum(e)-sum(s)-128+m*(sum(s)-1)
        for mask in range(8):
            cuts=[0]+[i+1 for i in range(3) if mask>>i&1]+[4]
            peak=max(sum((bits*n+7)//8 for n in e[a:b]) for a,b in zip(cuts,cuts[1:]))
            if peak>cap:
                continue
            spill=cuts[-2]
            row=(adds,4*m*spill,len(cuts)-1,peak,s,tuple(cuts))
            if spill not in candidates or row<candidates[spill]:
                candidates[spill]=row
    return tuple(candidates.values())


def sweep(cap,mode,bits=16):
    adds=traffic=peak=buffer=0
    selected=Counter()
    for (_,_,g),sizes in bundles().items():
        m=sum(sizes.values())
        plans=options(m,cap,bits,mode=="uniform")
        if mode!="passes":
            plans=[r for r in plans if r[1]==0]
        cost,io,_,size,s,cuts=min(plans)
        adds+=g*cost
        traffic+=g*io
        buffer=max(buffer,io//2)
        peak=max(peak,size)
        label="/".join("".join(str(v) for v in s[a:b]) for a,b in zip(cuts,cuts[1:]))
        selected[m,label]+=g
    print(f"cap={cap} bits={bits} mode={mode} peak={peak} adds={adds} io={traffic} buffer={buffer}")
    print(sorted(selected.items()))
    return adds,traffic


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for cap in (32768,49152,65536,98304,131072):
        u=sweep(cap,"uniform")
        a=sweep(cap,"single")
        b=sweep(cap,"passes")
        packed=sweep(cap,"single",11)
        assert b[0]<=packed[0]<=a[0]
        assert b[0]==3664016384<=a[0]<=u[0]
        if cap==32768:
            assert u==(4019653824,0)
        if cap==131072:
            assert a==b==u==(3664016384,0)
