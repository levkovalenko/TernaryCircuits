"""Greedily replace the signed two-wire expression with largest row support."""
from collections import defaultdict
from heapq import heappush, heappop
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v53'))
from circuit import Circuit, run


def synthesize(w,limit):
    circuit = Circuit()
    outputs = []
    for first in range(0,len(w),limit):
        rows = [{i:s for i,s in enumerate(row,1) if s}
                for row in w[first:first+limit].tolist()]
        uses = defaultdict(set)
        heap = []

        def update(r,i,j,insert):
            if i>j:
                i,j = j,i
            key = i,j,rows[r][i]*rows[r][j]
            support = uses[key]
            if insert:
                support.add(r)
            else:
                support.remove(r)
            if len(support)>1:
                heappush(heap,(-len(support),key))

        for r,row in enumerate(rows):
            for i,j in combinations(row,2):
                update(r,i,j,True)
        while heap:
            negative,key = heappop(heap)
            if len(uses[key])!=-negative:
                continue
            i,j,relative = key
            wire = circuit.add(i,j*relative)
            for r in sorted(uses[key]):
                row = rows[r]
                for x in row:
                    if x!=i and x!=j:
                        update(r,x,i,False)
                        update(r,x,j,False)
                update(r,i,j,False)
                sign = row.pop(i)
                other = row.pop(j)
                assert other==relative*sign
                row[wire] = sign
                for x in row:
                    if x!=wire:
                        update(r,x,wire,True)
        for row in rows:
            outputs.append(circuit.total(i*s for i,s in row.items()))
    return circuit, outputs


def solve(w,limit):
    circuit, outputs = synthesize(w,limit)
    return circuit.check(w,outputs)


if __name__=='__main__':
    run([4,16,64],solve)
