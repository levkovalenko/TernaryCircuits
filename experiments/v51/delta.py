"""Measure necessary conditions for exact incremental inference on actual Q8 inputs."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v25.report import read, write
p=root.parent/'v48'
weights={r['name']:r for r in read(root.parent/'v17/out/matrices.csv')}
def inputs():
    names=[r['name'] for r in read(p/'out/profile.csv')]
    assert len(names)==401 and set(names)==set(weights)
    stride=sum(4*int(w['groups']) for w in weights.values())
    n=len(read(p/'out/runs.csv'))-202
    assert 16<=n<=64
    q=np.memmap(p/'cache/q8.bin',mode='r',dtype=[('d','<f2'),('q','i1',(32,))])
    q=q.reshape(n,stride)
    offset=0
    for name in names:
        m=4*int(weights[name]['groups'])
        yield name,q[:,offset:offset+m]
        offset+=m
    assert offset==stride

def collect():
    records=[]
    for name,q in inputs():
        n=len(q)
        d=q['d'].astype(np.float32)
        z=q['q']
        x=z*d[:,:,None]
        assert np.isfinite(x).all()
        same=x[1:]==x[:-1]
        direct=x[1:]==0
        def blocks(mask,k):
            return int(mask.reshape(n-1,-1,k).all(-1).sum())
        # Four lanes separated by 32 belong to one 7-bit index.
        def trits(mask):
            return int(mask.reshape(n-1,-1,4,32).all(2).sum())
        records.append(dict(name=name,steps=n,coordinates=same.size,
            zeros=int(direct.sum()),equal=int(same.sum()),qequal=int((z[1:]==z[:-1]).sum()),
            dsame=int((d[1:]==d[:-1]).sum()),indices=trits(same),zeroindices=trits(direct),
            eq32=blocks(same,32),zero32=blocks(direct,32),qeq32=blocks(z[1:]==z[:-1],32),
            eq128=blocks(same,128),zero128=blocks(direct,128),
            vectors=blocks(same,q.shape[1]*32)))
    write(root/'out/delta.csv',records)

def summary(rows):
    assert {r['name'] for r in rows}==set(weights) and len(rows)==401
    n=int(rows[0]['steps'])
    for r in rows:
        assert int(r['steps'])==n
        assert int(r['coordinates'])==(n-1)*128*int(weights[r['name']]['groups'])
    def describe(label,part):
        def total(k):
            return sum(int(r[k])*int(weights[r['name']]['rows']) for r in part)
        pct=lambda k,w=1:round(100*w*total(k)/total('coordinates'),7)
        print(label,'equal%,zero%,Qequal%,scale_equal%,equal_index%,equal_32%,equal_128%,direct_zero128%',
            pct('equal'),pct('zeros'),pct('qequal'),pct('dsame',32),pct('indices',4),pct('eq32',32),pct('eq128',128),pct('zero128',128))
    print('steps',n,'transitions',n-1)
    describe('whole',rows)
    for family in sorted({r['name'].split('.')[-2] for r in rows}):
        describe(family,[r for r in rows if r['name'].split('.')[-2]==family])
    for key in ('coordinates','zeros','equal','indices','zeroindices','eq32','qeq32','zero32','eq128','zero128','vectors'):
        print('unweighted',key,sum(int(r[key]) for r in rows))
    for k in ('eq128','zero128'):
        print(k,'logical weight bytes per step (v42)',sum(30*int(r[k])*int(weights[r['name']]['rows']) for r in rows)/(n-1))
if __name__=='__main__':
    if '--collect' in sys.argv: collect()
    summary(read(root/'out/delta.csv'))
