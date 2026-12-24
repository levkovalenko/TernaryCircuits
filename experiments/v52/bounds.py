"""Finite alphabet bounds (fixed-rate generic ternary code, FP16 scales intact)."""
from statistics import median
from pathlib import Path
import math
import csv
root=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))

mats=read(root.parent/'v17/out/matrices.csv')
G=sum(int(r['groups'])*int(r['rows']) for r in mats)
assert len(mats)==401 and G==199987200
N=128*G
print('trits',N,'FP16 scales',G)
# bit_length(3**k) equals ceil(log2(3**k)) as 3**k is never a power of 2.
for k in (4,8,16,32,64,128,2048):
    bits=(3**k).bit_length()
    if N%k: continue
    size=(bits*(N//k)+7)//8+2*G
    print('block',k,'bits',bits,'bits/trit',bits/k,'bytes',size)
scan=[float(r['busy_s']) for r in read(root.parent/'v47/out/bandwidth.csv') if r['kernel']=='scan' and r['segments']=='1302']
assert len(scan)==5
base=30*G
compact=28*G
entropy=N*math.log2(3)/8+2*G
for label,size in [('v42',base),('v49',compact),('ideal_generic',entropy)]:
    print(label,'bytes',round(size,3),'vs v42 %',round(100*(size/base-1),5),
          'scan proxy ms',round(1000*size/base*median(scan),4))
print('possible byte saving vs v49 %',round(100*(1-entropy/compact),5))
print('128-trit fixed whole-byte minimum',((3**128).bit_length()+7)//8+2)
print('scan-only ideal speed ratio from v42',round(base/entropy,6))
print('scan-only ideal speed ratio from v49',round(compact/entropy,6))
# Within a two-output circuit sharing only signed sums on disjoint supports:
# let m,n be the same-sign/opposite-sign overlaps. An intermediate used twice
# may only use one sign class. Exhaustively check splitting either class.
for k in range(33):
    best=[0]
    for j in range(1,k+1):
        best.append(max(best[j-z]+z-1 for z in range(1,j+1)))
    assert best[k]==max(k-1,0)
print('restricted pair bound checked for all class sizes 0..32')
