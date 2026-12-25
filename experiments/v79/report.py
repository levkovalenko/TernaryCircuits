"""Audit V79 or V80 from its directory. --collect also needs the raw logits."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import math
import sys

root=Path.cwd()
sys.path.insert(0,str(root.parent))
from v45.report import phase,read,write

assert root.name in ('v79','v80')
compact=root.name=='v80'
names=['v80'] if compact else ['v71','one','eighth','history']
base=names[0]
out=root/'out'
cache=root/'cache'
collect='--collect' in sys.argv
if collect:
    import numpy as np
stock=root.parent/'v58/out'
ids=list(map(int,(stock/'continuation.ids').read_text().split()))
assert len(ids)==16
ref={int(r['pos']):r for r in read(stock/'checks.csv') if r['version']=='v46' and r['run']=='0'}
assert len(ref)==24 and int(ref[7]['top'])==ids[0]
mat=read(root.parent/'v17/out/matrices.csv')
blocks={r['name']:int(r['rows'])*int(r['groups']) for r in mat}
width=28 if compact else 30
raw=read(out/'runs.csv')
assert len({r['core'] for r in raw})==1
assert [(r['mode'],int(r['run']),int(r['count'])) for r in raw[:2]]==[(base,-1,16),(base,-1,1)]
assert len(raw)==18+9*16*len(names)

def publish(name,values):
    path=out/(name+'.csv')
    if collect:
        write(path,values)
    else:
        assert read(path)==[{k:str(v) for k,v in row.items()} for row in values],name

def layout():
    if collect:
        assert (cache/'pair.ids').read_bytes()==(stock/'prompt.ids').read_bytes()
        log=(cache/'bench.log').read_text()
        assert log.count('TC39 calls=401')==len(raw)
        def lines(tag):
            return [x.split(tag+',')[-1].split(',') for x in log.splitlines() if tag+',' in x]
        assert sorted(lines('PACK39'))==sorted([[name,'5',str(n*width)] for name,n in blocks.items()])
        use={k:int(v) for k,v in lines('USE80')}
        assert len(lines('USE80'))==len(use)==(401 if compact else 0)
        write(out/'layout.csv',[dict(name=k,allocated=n*width,used=use.get(k,n*width))
                               for k,n in blocks.items()])
        write(out/'load.csv',[dict(load_s=lines('LOAD')[0][0],peak_kib=lines('PEAK_KIB')[0][0])])
    rows=read(out/'layout.csv')
    assert len(rows)==len(blocks)==401
    assert {r['name']:int(r['allocated']) for r in rows}=={k:width*n for k,n in blocks.items()}
    for r in rows:
        n=blocks[r['name']]
        used=int(r['used'])
        assert used<=n*width
        if compact:
            assert 4<=used-27*n<=8194 and used%2==0
        else:
            assert used==n*width
    used=sum(int(r['used']) for r in rows)
    assert used==(5401113474 if compact else 5999616000)
    print('401 matrices allocated',width*sum(blocks.values()),'payload',used)
    print('load and peak',read(out/'load.csv')[0])

def digest(name,run,pos,top):
    if collect:
        tag='pair' if pos<8 else 'pair-'+name
        data=(cache/f'{tag}-{run}-{pos}.bin').read_bytes()
        values=np.frombuffer(data,dtype='<f4')
        assert values.size==248320 and np.isfinite(values).all() and int(values.argmax())==top
        if run==8:
            fixed[name,pos]=values.astype('d')
        return sha256(data).hexdigest()
    return saved[len(checks)]['sha256']

def validate_group(name,run,first,part):
    label='decode' if first else 'prefill'
    last=ids[0]
    for pos,row in enumerate(part,first):
        assert (row['mode'],int(row['run']),int(row['pos']))==(name,run,pos)
        assert int(row['count'])==(1 if first else 104 if pos==7 else 128)
        assert int(row['input'])==(-1 if not first else ids[pos-8] if run==8 else last)
        last=int(row['top'])
        h=digest(name,run,pos,last)
        assert len(h)==64 and 0<=last<248320
        if name==base:
            assert (h,last)==(ref[pos]['sha256'],int(ref[pos]['top']))
        if run!=8:
            assert stable.setdefault((name,pos),(last,h))==(last,h)
        checks.append(dict(version=name,run=run,pos=pos,top=last,sha256=h))
    if run!=8:
        phases.append(phase(name,run,label,part))

def quality():
    rows=[] if collect else read(out/'quality.csv')
    if collect:
        def logprob(z):
            x=z-z.max()
            return x-np.log(np.exp(x).sum())
        for name in names:
            for pos in range(8,24):
                a,b=fixed[base,pos],fixed[name,pos]
                lp,lq=logprob(a),logprob(b)
                rows.append(dict(version=name,pos=pos,reference=int(a.argmax()),predicted=int(b.argmax()),
                    cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),kl=float(np.exp(lp)@(lp-lq))))
        write(out/'quality.csv',rows)
    assert len(rows)==16*len(names)
    forced={(r['version'],r['pos']):r['top'] for r in checks if r['run']==8}
    for name in names:
        part=[r for r in rows if r['version']==name]
        assert [int(r['pos']) for r in part]==list(range(8,24))
        for r in part:
            i=int(r['pos'])
            assert int(r['predicted'])==forced[name,i] and int(r['reference'])==forced[base,i]
            assert -1.000001<=float(r['cosine'])<=1.000001 and -1e-10<=float(r['kl'])<math.inf
        same=sum(int(r['reference'])==int(r['predicted']) for r in part)
        free=sum(stable[name,i][0]==stable[base,i][0] for i in range(8,24))
        mean=lambda key:sum(float(r[key]) for r in part)/16
        print(name,'free',free,'fixed',same,'of 16','cosine %.6f KL %.6f'%(mean('cosine'),mean('kl')))

layout()
phases,checks,stable,fixed=[],[],{},{}
if not collect:
    saved=read(out/'checks.csv')
for r in range(2):
    validate_group(base,r,0,raw[2+8*r:10+8*r])
start=18
for r in range(9):
    for p in range(len(names)):
        name=names[(r+(p if r<4 else 3-p))%len(names)]
        validate_group(name,r,8,raw[start:start+16])
        start+=16
assert start==len(raw)
publish('phases',phases)
publish('checks',checks)
quality()
for label in ['prefill','decode']:
    for key in ['active_tps','wall_tps']:
        for name in ([base] if label=='prefill' else names):
            rates=lambda version:[p[key] for p in phases if p['phase']==label and p['version']==version]
            values=rates(name)
            assert len(values)==(2 if label=='prefill' else 8)
            ratios=[a/b for a,b in zip(values,rates(base))]
            print(name,label,key,'%.5f [%.5f, %.5f]'%(median(values),min(values),max(values)),
                  'within-run ratio %.5f wins %d'%(median(ratios),sum(x>1 for x in ratios)))
