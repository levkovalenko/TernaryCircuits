"""Estimate coding costs on held-out rows. Counts are kept for exact replay."""
import csv
from math import log2
from pathlib import Path
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:
        return {r['name']:r for r in csv.DictReader(f)}

rows=read(root/'out/counts.csv')
manifest=read(root.parent/'v17/out/matrices.csv')
assert rows.keys()==manifest.keys() and len(rows)==401
total=ndict=size=0
seen=set()
base=Counter()
cond=Counter()
counts=Counter()
for name,r in rows.items():
    m=manifest[name]
    ng=int(m['groups'])
    n=int(r['groups'])
    d=int(r['scales'])
    assert n==int(m['rows'])*ng and n%2==0 and 1<=d<=4096
    assert int(r['bytes'])==27*n+2*d+2
    total+=n
    size+=int(r['bytes'])
    ndict+=d
    family=name.split('.')[-2]
    targets={}
    for neighbor in ('left','above','layer'):
        for split in ('train','test'):
            c=np.array(list(map(int,r[split+'_'+neighbor].split())),dtype=np.int64).reshape(3,3)
            assert c.min()>=0
            valid=neighbor!='layer' or family in seen
            assert c.sum()==((n//2-ng)*127 if valid else 0)
            if valid:
                assert np.array_equal(targets.setdefault(split,c.sum(0)),c.sum(0))
            if split=='train':
                marginal=(c.sum(0)+.5)/(c.sum()+1.5)
                probability=(c+.5)/(c.sum(1,keepdims=True)+1.5)
            else:
                counts[neighbor]+=int(c.sum())
                base[neighbor]-=np.sum(c*np.log2(marginal))
                cond[neighbor]-=np.sum(c*np.log2(probability))
    seen.add(family)
print('matrices groups trits scale_entries max_entries',len(rows),total,128*total,ndict,max(int(r['scales']) for r in rows.values()))
print('payload dictionaries combined',27*total,2*(ndict+len(rows)),size)
for width in (28,30):
    print('vs',width,'saved bytes',width*total-size,'percent',f'{100*(1-size/(width*total)):.6f}')
print('log2(3)',f'{log2(3):.9f}','bits/weight_with_scales',f'{size/(16*total):.9f}')
print('neighbor heldout_trits independent conditional saved_bits_per_trit')
for k in counts:
    print(k,counts[k],*(f'{v/counts[k]:.10f}' for v in (base[k],cond[k],base[k]-cond[k])))
