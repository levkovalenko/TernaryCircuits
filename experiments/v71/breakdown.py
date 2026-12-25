"""Translate shape decisions to projections and measure held-out times."""
import csv
from collections import Counter
from pathlib import Path
from policy import fit,modes,lengths

root=Path.cwd()
plan,times=fit(root)
tail={'output.weight',*(f'blk.63.ffn_{k}.weight' for k in ('down','up','gate'))}
with (root.parent/'v17/out/matrices.csv').open() as source:
    shapes=Counter((int(r['rows']),int(r['groups'])) for r in csv.DictReader(source) if r['name'] not in tail)
assert len(shapes)==7 and sum(shapes.values())==397
print('n,count_base,count_pad,count_rev,base_s,pad_s,rev_s,policy_s,base_over_policy,pad_over_policy,rev_over_policy')
def chunk(n):
    k=[(*dim,n) for dim in shapes]
    counts=[sum(shapes[z[:2]] for z in k if plan[z]==mode) for mode in modes]
    costs=[sum(shapes[z[:2]]*times[z][2,mode or plan[z]] for z in k) for mode in modes+[None]]
    return counts+costs
for n in lengths+[1000]:
    row=chunk(n) if n!=1000 else [7*a+b for a,b in zip(chunk(128),chunk(104))]
    print(n,*row[:3],*(f'{v:.6f}' for v in row[3:]),*(f'{v/row[-1]:.6f}' for v in row[3:6]),sep=',')
