"""Matrix wall profile plus paired process-level controls."""
from pathlib import Path
from statistics import median
import csv
import hashlib
import sys
import numpy as np
root=Path(__file__).resolve().parent
cache=root/'cache'
out=root/'out'
sys.path.insert(0,str(root.parent))
from v25.report import read, write
from v45.report import phase, show
weights={r['name']:r for r in read(root.parent/'v17/out/matrices.csv')}

def collect_profile(rows):
    with (cache/'profile.csv').open() as f:
        raw=list(csv.reader(f))
    assert len(raw)==401*len(rows)
    names=[r[1] for r in raw[:401]]
    assert sorted(names)==sorted(weights)
    times=[]
    for i,r in enumerate(rows):
        part=raw[i*401:i*401+401]
        kind='capture' if i>=192 else r['mode']
        assert [(a,b) for a,b,c in part]==[(kind,n) for n in names]
        times.append([int(c) for a,b,c in part])
        assert sum(times[-1])*1e-9 < float(r['wall'])+.0001
    t=np.array(times[:192],dtype=np.int64).reshape(12,16,401)
    result=[]
    for j,name in enumerate(names):
        line=dict(name=name)
        for i in range(12):
            line[f'run{i}_ns']=int(t[i,:,j].sum())
            line[f'med{i}_ns']=int(np.median(t[i,:,j]))
        result.append(line)
    write(out/'profile.csv',result)
    assert (cache/'q8.bin').stat().st_size==sum(int(r['groups'])*136 for r in weights.values())*(len(rows)-192)
    log=(cache/'bench.log').read_text()
    assert log.count('TC39 calls=401')==len(rows)+10
    packed=[s.split("PACK39,")[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
    assert sorted(packed)==sorted([n,'5',str(30*int(r['rows'])*int(r['groups']))] for n,r in weights.items())

def main():
    collect='--collect' in sys.argv
    rows=read(out/'runs.csv')
    assert len({r['core'] for r in rows})==1
    rows=rows[2:]
    ref=[r for r in read(root.parent/'v45/out/checks.csv') if r['version']=='v42' and r['run']=='0']
    assert 216<=len(rows)<=264 and len(ref)==24
    if collect:
        assert (cache/'all.ids').read_bytes()==(root.parent/'v45/out/prompt.ids').read_bytes()
        collect_profile(rows[8:])
    else:
        saved=read(out/'checks.csv')
        assert len(saved)==len(rows)
    checks=[]
    for i,r in enumerate(rows):
        if i<8:
            run,pos,mode=0,i,'b32F'
        elif i<200:
            run,j=divmod(i-8,16)
            pos=j+8
            mode=('base','fused')[(run+run//2)%2]
        else:
            run,pos,mode=12,i-200+8,'base'
        assert (int(r['run']),int(r['pos']),r['mode'],int(r['count']))==(run,pos,mode,128 if pos<8 else 1)
        if pos<24:
            assert r['top']==ref[pos]['top']
        if pos>=8:
            assert r['input']==(ref[7]['top'] if pos==8 else rows[i-1]['top'])
        if collect:
            b=(cache/f'all-{run}-{pos}.bin').read_bytes()
            assert len(b)==248320*4
            digest=hashlib.sha256(b).hexdigest()
        else:
            digest=saved[i]['sha256']
        if pos<24: assert digest==ref[pos]['sha256']
        checks.append(dict(run=run,pos=pos,mode=mode,sha256=digest))
    print('v45 matched 216 vectors, capture steps',len(rows)-200)
    phases=[phase(rows[8+16*i]['mode'],i,'decode',rows[8+16*i:24+16*i]) for i in range(12)]
    profile=read(out/'profile.csv')
    assert sorted(r['name'] for r in profile)==sorted(weights)
    for k in ('base','fused'):
        show(phases,k)
    def pair(values):
        return [100*(values[i+i//2%2]/values[i+1-i//2%2]-1) for i in range(0,12,2)]
    for key in ('busy','wall'):
        delta=pair([r[key] for r in phases])
        print(key,'paired speed %',round(median(delta),3),'wins',sum(d>0 for d in delta),'/6')
    families=sorted({r['name'].split('.')[-2] for r in profile})
    print('family, count, base wall ms/step, fused wall ms/step, paired speed % (robust), wins')
    total=[sum(int(r[f'run{i}_ns']) for r in profile)/1e9 for i in range(12)]
    print('median timed matrix share %',round(median(100*s/r['wall'] for s,r in zip(total,phases)),2))
    for f in families:
        part=[r for r in profile if r['name'].split('.')[-2]==f]
        values=[sum(int(r[f'run{i}_ns']) for r in part)/16e6 for i in range(12)]
        trimmed=[sum(int(r[f'med{i}_ns']) for r in part) for i in range(12)]
        delta=pair(trimmed)
        print(f,len(part),*(round(median(v for v,r in zip(values,phases) if r['version']==k),3)
              for k in ('base','fused')),round(median(delta),2),sum(x>0 for x in delta))
    for name,data in [('phases',phases),('checks',checks)]:
        path=out/f'{name}.csv'
        if collect: write(path,data)
        else: assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
if __name__=='__main__': main()
