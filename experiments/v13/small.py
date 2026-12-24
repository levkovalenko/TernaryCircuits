"""Exact three-input comparison. Directions are identified up to overall sign."""
from contextlib import chdir
import csv
import ctypes as ct
from itertools import combinations,product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"v6"
sys.path.append(str(OLD))
from prepare import group,tensors,decode

V = np.array([v for v in product((0,1,-1),repeat=3)
              if next((x for x in v if x),0)==1],dtype="i4")
N = len(V)
FULL = (1<<N)-1
MASKS = np.arange(FULL+1,dtype="i4")
BITS = 1<<np.arange(N,dtype="i4")
SIZE = np.bitwise_count(MASKS)
SINGLE = int(BITS[np.count_nonzero(V,axis=1)==1].sum())
OUT = HERE/"out"


def construction():
    # BFS in the directed subset lattice. Only ternary intermediate nodes.
    ways = [[] for _ in V]
    for i,j in combinations(range(N),2):
        for k in np.flatnonzero(np.any(np.all(
                V[:,None,:]==(V[i]+np.array([1,-1])[:,None]*V[j])[None,:,:],axis=2),axis=1)):
            ways[k].append(int(BITS[i]|BITS[j]))
        for k in np.flatnonzero(np.all(V==V[j]-V[i],axis=1)):
            ways[k].append(int(BITS[i]|BITS[j]))
    cost = np.full(FULL+1,99,dtype="i4")
    cost[SINGLE]=0
    for m in range(SINGLE,FULL+1):
        if cost[m]==99:
            continue
        for i,parents in enumerate(ways):
            if m&1<<i==0 and any(m&t==t for t in parents):
                cost[m|1<<i]=cost[m]+1
    # Hidden construction nodes need not be visible in the selector.
    for bit in BITS:
        np.minimum(cost,cost[MASKS|bit],out=cost)
    return cost


def representations():
    # Enumerate signed subsets, including dependent ones for the free dictionary.
    exact = np.full((FULL+1,N),99,dtype="i4")
    for start in range(0,3**N,50000):
        z = np.arange(start,min(start+50000,3**N),dtype="i4")[:,None]
        coeff = (z//(3**np.arange(N,dtype="i4")))%3-1
        w = coeff@V
        ok = (abs(w).max(axis=1)<=1)&(w[np.arange(len(w)),(w!=0).argmax(axis=1)]==1)
        lookup = np.zeros(27,dtype="i4")
        lookup[13+V@[9,3,1]]=np.arange(N)
        target = lookup[13+w[ok]@[9,3,1]]
        masks = (coeff[ok]!=0)@BITS
        exact[masks,target] = SIZE[masks]
    for bit in BITS:
        np.minimum(exact,exact[MASKS^ (MASKS&bit)],out=exact)
    return exact


def options(exact):
    triples = np.array(list(combinations(range(N),3)))
    a,b,c = V[triples].transpose(1,0,2)
    det = (np.cross(a,b)*c).sum(axis=1)
    ids = BITS[triples[det!=0]].sum(axis=1)
    out = np.column_stack([(exact[ids]<=i)@BITS for i in [1,2,3]])
    assert np.array_equal(out[:,0],ids)
    # Seed with a full cover, so p=5 has a short optimality witness.
    left = FULL
    order = []
    while left:
        j = int(np.argmax(np.bitwise_count(out[:,0]&left)))
        order.append(j)
        left &= ~int(out[j,0])
    order += [i for i in range(len(out)) if i not in order]
    assert len(order)==246
    return np.ascontiguousarray(out[order],dtype="i4")


def solve(freq,exact,cost,opts):
    if freq.shape!=(N,) or min(freq)<1 or sum(map(int,freq))>1_000_000:
        raise ValueError("Expected 13 positive frequencies, total <= 1M")
    loss = ((MASKS[:,None]&BITS)!=0)@freq
    free = cost+(exact-1)@freq
    free[exact.max(axis=1)>N] = np.iinfo("i4").max
    f = ct.CDLL(str(HERE/"basis_search.so")).solve
    arr = np.ctypeslib.ndpointer("i4",flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int,arr,arr,arr,ct.c_int,ct.c_int,arr]
    f.restype = ct.c_int
    for p in range(1,6):
        mask = int(np.argmin(np.where(SIZE<=3*p,free,np.iinfo("i4").max)))
        lower = int(free[mask])
        answer = np.full(p,-1,dtype="i4")
        val = f(len(opts),opts,loss,cost,p,lower,answer)
        bases = opts[answer[answer>=0],0]
        used = np.bitwise_or.reduce(bases)
        terms = exact[bases].min(axis=0)
        assert terms.max()<=3 and lower<=val==cost[used]+(terms-1)@freq
        yield p,val,cost[used],lower,cost[mask],mask," ".join(map(str,bases))


def samples():
    yield "uniform",np.full(N,16,dtype="i4")
    with chdir(OLD):
        raw = tensors()
        for kind,w in [("pair",group(raw,0)),("down",decode(raw["down"][:,0,:]))]:
            x = w[:,:3].astype("i4")
            ids = abs(x@[9,3,1])
            yield kind,np.bincount(ids,minlength=14)[V@[9,3,1]].astype("i4")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cost = construction()
    exact = representations()
    opts = options(exact)
    with (OUT/"small.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("sample p ops build free free_build free_mask bases frequencies".split())
        for name,freq in samples():
            for row in solve(freq,exact,cost,opts):
                writer.writerow((name,*row," ".join(map(str,freq))))
                print(name,*row,flush=True)
