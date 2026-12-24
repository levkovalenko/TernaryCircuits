"""Verify every bilinear coefficient over Z. Count products before SIMD lowering."""
from pathlib import Path
import csv
from itertools import product

# Each triple gives the two linear forms and the signs for C00,C01,C10,C11.
terms=[
    ((1,0,0,1),(1,0,0,1),(1,0,0,1)),
    ((0,0,1,1),(1,0,0,0),(0,0,1,-1)),
    ((1,0,0,0),(0,1,0,-1),(0,1,0,1)),
    ((0,0,0,1),(-1,0,1,0),(1,0,1,0)),
    ((1,1,0,0),(0,0,0,1),(-1,1,0,0)),
    ((-1,0,1,0),(1,1,0,0),(0,0,0,1)),
    ((0,1,0,-1),(0,0,1,1),(1,0,0,0))]
for i,j,k in product(range(4),repeat=3):
    want=int(i//2==k//2 and j%2==k%2 and i%2==j//2)
    assert sum(a[i]*b[j]*c[k] for a,b,c in terms)==want
print("64 bilinear coefficients agree over Z")
print("2x2 products",len(terms),"input additions",sum(sum(map(abs,v))-1 for a,b,_ in terms for v in (a,b)),
      "output additions",sum(sum(map(abs,c)) for _,_,c in terms)-4)

root=Path(__file__).resolve().parent
with (root.parent/'v17/out/matrices.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==401
weights={r["name"]:128*int(r["rows"])*int(r["groups"]) for r in rows}
assert all(int(r["rows"])%32==0 for r in rows)
p=sum(weights.values())
out=weights['output.weight']
# Qwen35 selects the requested output positions before the last FFN.
tail=sum(weights["blk.63.ffn_"+field+".weight"] for field in ("up","gate","down"))
out+=tail
body=p-out
print("last FFN",tail,"single-token weights",out,"multi-token weights",body)
for n in [1,2,5,8,16,32,64,128]:
    # The current runtime splits into batches of five, then single-token tails.
    paired=n//5*4
    direct=body*n+out
    saving=body*paired//8
    print("tokens",n,"direct",direct,"rank7",direct-saving,"saving",saving,
          "percent",round(100*saving/direct,4))
    if n==5:
        print("paired VPMADDWD equivalents",paired*body//32,(paired*body-saving)//32)
        print("5+6 trace saving percent",round(100*saving/(direct+6*p),4))
