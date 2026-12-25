"""Count logical bytes of complete packed reads for a fixed loop schedule."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
with open(root.parent/'v17/out/matrices.csv') as f:
    matrices=list(csv.DictReader(f))
assert len(matrices)==401
tail={'output.weight',*(f'blk.63.ffn_{k}.weight' for k in ('down','up','gate'))}
assert tail.issubset({r['name'] for r in matrices})

def schedule(n,width):
    result=[]
    while n:
        step=min(n,width) if width==128 else 32 if n>=32 else 16 if n>=16 else 1
        result.append(step)
        n-=step
    return result

def account(n,width):
    compulsory=reads=calls=0
    for m in matrices:
        tokens=1 if m['name'] in tail else n
        size=30*int(m['rows'])*int(m['groups'])
        compulsory+=size
        groups=schedule(tokens,width)
        assert sum(groups)==tokens
        reads+=size*len(groups)
        calls+=len(groups)
    return compulsory,reads,calls

assert schedule(104,32)==[32]*3+[1]*8
print('tokens schedule unique_bytes logical_bytes matrix_passes')
for size in [1,104,128,1000]:
    for width in [32,128]:
        chunks=[size] if size!=1000 else [128]*7+[104]
        counts=[account(n,width) for n in chunks]
        assert len({c[0] for c in counts})==1
        print(size,width,counts[0][0],sum(c[1] for c in counts),sum(c[2] for c in counts))

print('B R working_bytes_q160_weights_output')
for b in (32,64,104,128):
    for r in (16,32,64):
        print(b,r,160*b+30*r+4*b*r)

# Distinct weight/activation/output objects in a phase project a 3D set.
# Use the conservative bound allowing newly created zero accumulators.
from math import isqrt
print('tokens cache_bytes compulsory_bytes phase_bound_bytes combined_lower_bytes')
for m in [32768,1048576]:
    limit=isqrt(m**3//(480*136*64))
    for n in [1,104,128]:
        sums=[0,0,0]
        for r in matrices:
            b=1 if r['name'] in tail else n
            tiles=int(r['rows'])//16
            g=int(r['groups'])
            ops=tiles*g*b
            compulsory=480*tiles*g+136*g*b+64*tiles*b
            segmented=((ops-1)//limit)*m
            for i,x in enumerate((compulsory,segmented,max(compulsory,segmented))):
                sums[i]+=x
        print(n,m,*sums)
