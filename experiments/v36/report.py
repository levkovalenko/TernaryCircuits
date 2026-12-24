"""Evaluate top-64 quartets and ideal and Huffman coding using full signed octets."""
from pathlib import Path
import math
import csv
import heapq
import sys
import struct
from collections import Counter

root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"

def cost(h):
    queue=[x for x in h if x]
    heapq.heapify(queue)
    total=0
    while len(queue)>1:
        merged=heapq.heappop(queue)+heapq.heappop(queue)
        total+=merged
        heapq.heappush(queue,merged)
    return total

def stats(name,h):
    n=sum(h)
    a=[sum(h[i::81]) for i in range(81)]
    b=[sum(h[i:i+81]) for i in range(0,len(h),81)]
    left=sorted(range(81),key=lambda i:-a[i])[:64]
    right=sorted(range(81),key=lambda i:-b[i])[:64]
    hit=sum(h[i+81*j] for i in left for j in right)
    bits=math.fsum(x*math.log2(n/x) for x in h if x)
    return dict(name=name,n=n,support=sum(bool(x) for x in h),entropy_bits=round(bits,6),
                huffman_bits=cost(h),hot64_pairs=hit,top4096=sum(sorted(h,reverse=True)[:4096]))

def collect(reference):
    names=(cache/"order").read_text().splitlines()
    assert names==[r["name"] for r in reference]
    overall=Counter()
    records=[]
    with (cache/"freq").open("rb") as f:
        for name in names:
            h=struct.unpack("<6561I",f.read(6561*4))
            records.append(stats(name,h))
            overall.update(dict(enumerate(h)))
        assert f.read()==b""
    h=[overall[i] for i in range(6561)]
    records.append(stats("global",h))
    with (out/"matrices.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    (out/"histogram.csv").write_text("code,count\n"+"".join(f"{i},{x}\n" for i,x in enumerate(h)))

ref=list(csv.DictReader((root.parent/"v28/out/census.csv").open()))
if "--collect" in sys.argv:
    collect(ref)
data=list(csv.DictReader((out/"matrices.csv").open()))
assert len(data)==402
assert all(x["name"]==r["name"] and x["n"]==r["octets"] for x,r in zip(data,ref))
hist=list(csv.DictReader((out/"histogram.csv").open()))
assert [int(r["code"]) for r in hist]==list(range(6561))
assert {k:str(v) for k,v in stats("global",[int(r["count"]) for r in hist]).items()}==data[-1]
n=int(data[-1]["n"])
assert sum(int(x["n"]) for x in data[:-1])==n==3199795200
print("signed octets",n,"uniform entropy",math.log2(6561))
for name,rows in [("global",data[-1:]),("per matrix",data[:-1])]:
    def total(k):return sum(float(r[k]) for r in rows)
    print(name,"minimum support",min(int(r["support"]) for r in rows))
    for k in ("entropy_bits","huffman_bits"):
        bits=total(k)
        print(k,round(bits/n,6),"bits/octet, weights with scales (GB)",round((bits+n)/8e9,6))
    for k in ("hot64_pairs","top4096"):
        print(k,round(100*total(k)/n,5),"%")

# Compare with frequency-free fixed radix blocks. Assume consecutive bit packing.
for length in (8,16,32,64,128):
    bits=(3**length-1).bit_length()
    assert 8*n%length==0 and 2**(bits-1)<3**length<=2**bits
    size=(bits*(8*n//length)+n)/8
    print("trits",length,"fixed bits",bits,"including scales (GB)",round(size/1e9,6))
