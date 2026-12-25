"""Classify integral cube-preserving maps and affine masks on four trits."""
from itertools import product, permutations, combinations
import numpy as np

cube=np.array(list(product((-1,0,1),repeat=4)),dtype=np.int32)
legal=cube[np.max(np.abs(cube@cube.T),axis=1)<=1]
assert len(legal)==9 and np.all(abs(legal).sum(axis=1)<=1)
print('possible matrix rows',len(legal),'invertible maps',24*16)
# Disjoint masks with two bits each, affine digit triples must have equal gaps.
pairs=[]
for i,j in combinations(range(8),2):
    mask=(1<<i)|(1<<j)
    for a,b,c in combinations([0,1<<i,1<<j,mask],3):
        if b-a==c-b:
            pairs.append((mask,b,b-a))
print('two-bit affine choices',len(pairs))
valid=[]
for choice in permutations(pairs,4):
    if sum(p[0] for p in choice)!=255 or len({p[0] for p in choice})!=4:
        continue
    if any(a[0]&b[0] for a,b in combinations(choice,2)):
        continue
    valid.append(choice)
assert len(valid)==384
print('disjoint affine bases (positive slopes)',len(valid))
for choice in valid:
    masks,offsets,steps=np.array(choice).T
    encoded=(cube*steps+offsets).sum(axis=1)
    assert np.unique(encoded).size==81 and encoded.max()<=255
    assert np.array_equal((encoded[:,None]&masks)-offsets,cube*steps)
# Generate two exact choices for the SIMD experiment below.
def make_lut(reverse,offset):
    shifts=np.arange(4)[::-1] if reverse else np.arange(4)
    factors=4**shifts
    encoded=((cube+offset)*factors).sum(axis=1)
    assert np.all(((encoded[:,None] & (3*factors))-offset*factors)==cube*factors)
    return encoded
for rev,offset in [(False,1),(True,2)]:
    codes=make_lut(rev,offset)
    print('axes reversed',rev,'offset',offset,'range',codes.min(),codes.max())
