"""Check the prefix identity on a basis for all weight words."""
from itertools import product
for u in product(range(3),repeat=4):
    p=sum(d*4**j for j,d in enumerate(u))
    for j in range(4):
        a,b,c,d=[int(i==j) for i in range(4)]
        result=p*d+(p&63)*(4*c-d)+4*(p&15)*(4*b-c)+16*(p&3)*(4*a-b)
        assert result==64*u[j]
# Number of single-lane input quartets satisfying all 3 adjacent constraints.
counts=[1]*256
for step in range(3):
    counts=[sum(counts[x+128] for x in range(-128,128) if -128<=4*x-y<=127)
            for y in range(-128,128)]
print("81 weight codes x 4 basis directions agree")
print("eligible fraction for four iid uniform signed bytes",sum(counts)/256**4)
print("eligible fraction for 16 iid uniform signed bytes",(sum(counts)/256**4)**4)
