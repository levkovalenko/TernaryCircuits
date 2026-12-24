"""Enumerate all ternary shear trees and shared programs through four additions."""
from functools import lru_cache
from itertools import combinations,product
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def key(v):
    if next((a for a in v if a),0)<0:
        return tuple(-a for a in v)
    return tuple(v)


class Space:
    def __init__(self,n):
        self.n=n
        self.v=sorted({key(v) for v in product((-1,0,1),repeat=n) if any(v)})
        self.id={v:i for i,v in enumerate(self.v)}
        self.root=tuple(i for i,v in enumerate(self.v) if sum(map(abs,v))==1)
        self.ones={}

    @lru_cache(None)
    def sums(self,ids):
        out=0
        for sign in product((-1,1),repeat=len(ids)-1):
            v=key(tuple(sum(a*b for a,b in zip((1,*sign),x))
                        for x in zip(*(self.v[i] for i in ids))))
            if v in self.id:
                out |= 1<<self.id[v]
        return out

    @lru_cache(None)
    def reach(self,ids):
        # Cumulative coverage in <= 1, 2, ..., n-1 terms.
        masks=[]
        mask=0
        for size in range(1,self.n):
            for subset in combinations(ids,size):
                mask |= self.sums(subset)
            masks.append(mask)
        return tuple(masks)

    @lru_cache(None)
    def children(self,basis):
        result=set()
        for i,j in combinations(basis,2):
            new=self.sums((i,j))
            while new:
                k=(new&-new).bit_length()-1
                new &= new-1
                for drop in (i,j):
                    result.add(tuple(sorted((set(basis)-{drop})|{k})))
        return sorted(result)

    def families(self,limit):
        # Deduplicate by the set of entire bases. Future edges may use any node.
        layer={(self.root,)}
        for e in range(limit+1):
            covers=set()
            for states in layer:
                unions=[0]*(self.n-1)
                for basis in states:
                    for j,mask in enumerate(self.reach(basis)):
                        unions[j] |= mask
                covers.add(tuple(unions))
            yield len(layer),covers
            if e<limit:
                layer={tuple(sorted((*s,c))) for s in layer for b in s
                       for c in self.children(b) if c not in s}

    def programs(self,limit):
        layer={self.root}
        for e in range(limit+1):
            yield len(layer),{self.reach(ids) for ids in layer}
            if e<limit:
                next_layer=set()
                for ids in layer:
                    # Even when ids is redundant, a new value can use any pair.
                    new=self.reach(ids)[1] & ~self.reach(ids)[0]
                    while new:
                        k=(new&-new).bit_length()-1
                        new &= new-1
                        next_layer.add(tuple(sorted((*ids,k))))
                layer=next_layer

    def samples(self):
        yield "uniform",[16]*len(self.v)
        from experiment import OLD,tensors,group,decode
        from contextlib import chdir
        with chdir(OLD):
            data=tensors()
            for k,w in (("pair",group(data,0)),("down",decode(data["down"][:,0,:]))):
                counts=[0]*len(self.v)
                for row in w[:,:self.n]:
                    if row.any():
                        counts[self.id[key(tuple(map(int,row)))]]+=1
                yield k,counts


def minimize(space,limit):
    samples=list(space.samples())
    total=[sum(f) for _,f in samples]

    @lru_cache(None)
    def missing(mask):
        return tuple(t-sum(v for i,v in enumerate(f) if mask>>i&1)
                     for t,(_,f) in zip(total,samples))

    best=[[10**9]*len(samples) for _ in range(2)]
    for e,steps in enumerate(zip(space.families(limit),space.programs(limit))):
        for method,(_,covers) in enumerate(steps):
            for masks in covers:
                sums=map(sum,zip(*(missing(mask) for mask in masks)))
                for i,s in enumerate(sums):
                    best[method][i]=min(best[method][i],e+s)
        for i,(name,_) in enumerate(samples):
            assert best[0][i]>=best[1][i]
            yield (space.n,name,e,steps[0][0],steps[1][0],best[0][i],best[1][i])


if __name__=="__main__":
    with (HERE/"out/exact.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("n sample budget tree_states dag_states tree dag".split())
        for n in (3,4):
            for row in minimize(Space(n),4):
                writer.writerow(row)
                print(*row,flush=True)
