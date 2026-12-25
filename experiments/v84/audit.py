"""Recompute rates from synchronized calls and audit independent test inputs."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import math
import re
import numpy as np

exp=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(exp))
from v45.report import phase,read,write
driver=exp/'v81'
cache=driver/'cache'
out=exp/'v84/out'
short=['ru','en','code']
long=['legacy','fresh']
cases={'stock':short,'mixed':short,'long':long,'original':['fresh']}
external={'stock','original'}
exact=['v71','v81','v82']
names=exact+['v83','v84','eighth']

def plan(label,number):
    if label in external:
        yield 'stock',0,0,[64] if label=='stock' else [128]*7+[104]
        for r in range(2):
            yield 'stock',r,8,[1]*16
        return
    large=label=='long'
    options=['v71','v82'] if large else exact
    for r in range(1 if large else 2):
        for j in range(len(options)):
            yield options[(number+(-1-j if r else j))%len(options)],r,0,([128]*7+[104] if large else [64])
    options=options+['v83','v84']
    for r in range(4 if large else 2):
        for j in range(len(options)):
            yield options[(number+r//2+(-1-j if r%2 else j))%len(options)],r,8,[1]*16
    for mode in names[3:]:
        yield mode,9,8,[1]*16

def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))

def overlap(a,b):
    # Longest exact common contiguous segment of two token sequences.
    dp=[0]*(len(b)+1)
    result=0
    for x in a:
        dp=[0]+[v+1 if x==y else 0 for v,y in zip(dp,b)]
        result=max(result,max(dp))
    return result

def audit(label,collect):
    raw=read(driver/'out'/(label+'.csv'))
    assert {r['core'] for r in raw}=={'2'}
    assert [(r['mode'],r['run'],r['count']) for r in raw[:2]]==[(label,'-1','16'),(label,'-1','1')]
    def path(key):
        return out/(label+'-'+key+'.csv')
    def assert_saved(key,values):
        if collect: write(path(key),values)
        else: assert read(path(key))==[{k:str(v) for k,v in row.items()} for row in values],key
    if not collect:
        saved=read(path('checks'))
        if label not in external: quality=read(path('quality'))
    old=(exp/'v45/out/prompt.ids').read_text().split()
    legacy=(exp/'v58/out/prompt.ids').read_text().split()
    reference={int(r['pos']):r['sha256'] for r in read(exp/'v58/out/checks.csv')
               if r['version']=='v46' and r['run']=='0'}
    assert prefix(old,legacy)==959
    rows,phases,checks,inputs,metrics=[],[],[],[],[]
    at=2
    for index,key in enumerate(cases[label]):
        loc=out/(key+'.ids')
        if collect:
            source=(cache/(label+'-'+key+'.ids')).read_bytes()
            if label in ('mixed','original'): assert source==loc.read_bytes()
            else: loc.write_bytes(source)
        prompt=loc.read_text().split()
        assert len(prompt)==(1000 if key in long else 64)
        if key=='legacy': assert prompt==legacy
        common=overlap(old,prompt)
        if key!='legacy': assert common<32
        inputs.append(dict(case=key,length=len(prompt),sha256=sha256(loc.read_bytes()).hexdigest(),
                           common_prefix=prefix(old,prompt),longest_shared_run=common))
        top,hashes,vectors={},{},{}
        for mode,run,start,counts in plan(label,index):
            part=raw[at:at+len(counts)]
            at+=len(counts)
            assert len(part)==len(counts)
            for pos,(row,count) in enumerate(zip(part,counts),start):
                assert (row['mode'],int(row['run']),int(row['pos']),int(row['count']))==(mode,run,pos,count)
                pred=int(row['top'])
                assert 0<=pred<248320
                if not start: assert row['input']=='-1'
                else:
                    parent={'v83':'v71','v84':'v82','eighth':'v71'}.get(mode,mode)
                    prev=top[parent,7 if key in long else 0] if pos==8 else top['v71' if run==9 else mode,pos-1]
                    assert int(row['input'])==prev
                if collect:
                    data=(cache/f'{label}-{key}-{mode}-{run}-{pos}.bin').read_bytes()
                    h=sha256(data).hexdigest()
                    v=np.frombuffer(data,dtype='<f4')
                    assert len(v)==248320 and np.isfinite(v).all() and int(v.argmax())==pred
                    if start and ((run==0 and mode=='v71') or run==9): vectors[mode,pos]=v.astype('d')
                else: h=saved[len(checks)]['sha256']
                assert len(h)==64
                if run!=9:
                    assert hashes.setdefault((mode,pos),h)==h
                    assert top.setdefault((mode,pos),pred)==pred
                    if key=='legacy' and mode in exact: assert h==reference[pos]
                else:
                    top[mode+'-fixed',pos]=pred
                    hashes[mode+'-fixed',pos]=h
                checks.append(dict(case=key,version=mode,run=run,pos=pos,top=pred,sha256=h))
            if run!=9:
                phases.append(dict(case=key,**phase(mode,run,'decode' if start else 'prefill',part)))
        if label not in external:
            for (mode,pos),h in hashes.items():
                if mode in exact: assert h==hashes['v71',pos]
                if mode.startswith('v84'): assert h==hashes[mode.replace('v84','v83'),pos]
            for mode in names[3:]:
                for pos in range(8,24):
                    if collect:
                        a,b=vectors['v71',pos],vectors[mode,pos]
                        def lp(x):
                            t=x-x.max()
                            return t-np.log(np.exp(t).sum())
                        logp=lp(a)
                        kl=float(np.exp(logp)@(logp-lp(b)))
                    else:
                        kl=float(quality[len(metrics)]['kl'])
                    assert -1e-10<=kl<math.inf
                    metrics.append(dict(case=key,version=mode,pos=pos,expected=top['v71',pos],
                              free=top.get((mode,pos),''),forced=top[mode+'-fixed',pos],kl=kl))
    assert at==len(raw)
    assert len({r['sha256'] for r in inputs})==len(inputs)
    if label in ('mixed','original'):
        existing=read(out/('stock-inputs.csv' if label=='mixed' else 'long-inputs.csv'))
        for info in inputs:
            assert info['sha256']==next(e['sha256'] for e in existing if e['case']==info['case'])
    assert_saved('inputs',inputs)
    assert_saved('checks',checks)
    assert_saved('phases',phases)
    if metrics: assert_saved('quality',metrics)
    if collect:
        log=(cache/(label+'.log')).read_text()
        assert [x.split(',')[1] for x in log.splitlines() if x.startswith('CASE,')]==cases[label]
        eos=re.search(r"EOS token\s*= (\d+)",log).group(1)
        if label=='stock': (out/'eos.txt').write_text(eos+'\n')
        else: assert eos==(out/'eos.txt').read_text().strip()
        if label not in external:
            assert log.count('TC39 calls=401')==len(raw)
            layout=sorted(x.split('PACK39,')[-1].split(',') for x in log.splitlines() if 'PACK39,' in x)
            expected=sorted([r['name'],'5',str(30*int(r['rows'])*int(r['groups']))]
                           for r in read(exp/'v17/out/matrices.csv'))
            assert layout==expected and len(layout)==401
            for line in log.splitlines():
                if line.startswith('CASE,'): case=line.split(',')[1]
                if line.startswith('PREFILL,'): _,version,run=line.split(',')
                if line.startswith('REUSE82,'):
                    assert version=='v82'
                    _,m,g,n,u,skip=line.split(',')
                    rows.append(dict(case=case,run=run,rows=m,groups=g,n=n,unique=u,saved_lanes=skip))
            write(path('reuse'),rows)
    if label not in external:
        for r in read(path('reuse')):
            n,u=int(r['n']),int(r['unique'])
            assert 0<u<n and int(r['saved_lanes'])==4*((n+3)//4-(u+3)//4)
    print(label,len(raw),'calls',len(checks),'audited outputs',len(phases),'timed phases')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('labels',nargs='*')
    args=parser.parse_args()
    for label in args.labels or cases:
        audit(label,args.collect)
