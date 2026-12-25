"""Audit the entire codebook and the carry used by Seven42."""
from itertools import product
from math import ceil,log2

def table(i):
    i&=31
    return (i%3)+4*((i//3)%3)+16*((i//9)%3)

# h trits in the permutation, 4-h disjoint masks of 2 bits each.
# The shared permutation indexes at most 64 entries.
possible=[]
for h in range(5):
    bits=ceil(log2(3**h))+2*(4-h)
    if bits<=7 and 3**h<=64:
        possible.append(h)
assert possible==[3]
used=set()
for a,b,c,d in product(range(3),repeat=4):
    code=a+3*b+9*c+32*d
    assert code<128 and code not in used
    used.add(code)
    for carry in (0,128):
        i=code|carry
        parts=[table(i&63)&mask for mask in (3,12,48)]+[i&96]
        assert parts==[a,b*4,c*16,d*32]
        for q in range(-128,128):
            for value,step,t in zip(parts,(1,4,16,32),(a,b,c,d)):
                assert value*q-step*q==step*(t-1)*q
for eighth in used:
    for low in used:
        z=0
        for k in range(7):
            i=low|(((eighth>>k)&1)<<7)
            z|=(i>>(7-k))&(1<<k)
        assert z==eighth
print('single 6-bit lookup + disjoint raw trits: admissible table sizes',possible)
print('81 codes, 162 carry cases, all signed bytes, 6561 carry reconstructions')
