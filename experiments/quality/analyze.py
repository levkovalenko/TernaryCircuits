"""Audit greedy prefixes, teacher forcing and sampled compute to first EOS."""
from pathlib import Path
from statistics import median, mean
from math import isfinite
import sys
import argparse

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v84.audit import cases, plan, read, write, out, driver

EOS = int((out/'eos.txt').read_text())


def cut(ids):
    return ids[:ids.index(EOS)+1] if EOS in ids else ids


def divergence(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),
                min(len(a),len(b))+1 if len(a)!=len(b) else '')


def records(label):
    raw=read(driver/'out'/(label+'.csv'))
    checks=read(out/(label+'-checks.csv'))
    scores=read(out/(label+'-quality.csv'))
    assert len(raw)==len(checks)+2
    assert len(scores)==len(cases[label])*3*16
    at=0
    for index,key in enumerate(cases[label]):
        runs={}
        hashes={}
        for mode,run,start,counts in plan(label,index):
            rows=raw[2+at:2+at+len(counts)]
            for j,(r,c,n) in enumerate(zip(rows,checks[at:at+len(counts)],counts),start):
                assert (key,mode,str(run),str(j),r['top'])==tuple(c[k] for k in ('case','version','run','pos','top'))
                assert (r['mode'],int(r['run']),int(r['pos']),int(r['count']))==(mode,run,j,n)
                assert hashes.setdefault((mode,j,run==9),c['sha256'])==c['sha256']
            at+=len(counts)
            runs[mode,run,start]=rows
        pre=runs['v71',0,0]
        first=int(pre[-1]['top'])
        assert first!=EOS
        for (mode,j,forced),digest in hashes.items():
            if mode=='v82': assert digest==hashes['v71',j,False]
            if mode=='v84': assert digest==hashes['v83',j,forced]
        def predictions(mode,run):
            return [int(r['top']) for r in runs[mode,run,8]]
        ref=predictions('v71',0)
        limit=len(cut(ref))
        assert len(ref)==16
        for (mode,run,start),rows in runs.items():
            if start:
                assert [int(r['input']) for r in rows]==[first]+(ref if run==9 else predictions(mode,run))[:-1]
        for mode in ('v71','v83','eighth'):
            metrics=[r for r in scores if r['case']==key and r['version']==mode]
            if mode=='v71':
                forced,kl=ref,[0.]*16
            else:
                forced=predictions(mode,9)
                assert [int(r['pos']) for r in metrics]==list(range(8,24))
                assert [int(r['expected']) for r in metrics]==ref
                assert [int(r['forced']) for r in metrics]==forced
                kl=[float(r['kl']) for r in metrics]
                assert all(isfinite(x) and x>=-1e-10 for x in kl)
            result=dict(case=key,version=mode,ref_steps=limit,
                        hits=sum(x==y for x,y in zip(ref[:limit],forced)),
                        first_fixed=divergence(ref[:limit],forced[:limit]),
                        mean_kl=f'{mean(kl[:limit]):.9f}')
            if mode=='eighth':
                assert all(not r['free'] for r in metrics)
                yield dict(result,first_free='',free_steps='',stop='',reps='',busy_s='',wall_s='',
                           busy16_s='',wall16_s='',prefill_busy_s='',prefill_wall_s='')
                continue
            free=cut(predictions(mode,0))
            if mode=='v83':
                assert [int(r['free']) for r in metrics]==predictions(mode,0)
                assert divergence(cut(ref),free)==result['first_fixed']
            times=[rows for (m,r,s),rows in runs.items() if m==mode and r!=9 and s==8]
            def duration(clock,n):
                return f'{median(sum(float(row[clock]) for row in rows[:n]) for rows in times):.6f}'
            yield dict(result,first_free=divergence(cut(ref),free),free_steps=len(free),
                       stop='EOS' if free[-1]==EOS else 'limit',reps=len(times),
                       busy_s=duration('busy',len(free)),wall_s=duration('wall',len(free)),
                       busy16_s=duration('busy',16),wall16_s=duration('wall',16),
                       prefill_busy_s=f'{sum(float(r["busy"]) for r in pre):.6f}',
                       prefill_wall_s=f'{sum(float(r["wall"]) for r in pre):.6f}')
    assert at==len(checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    rows=[row for label in ('mixed','long') for row in records(label)]
    file=root/'out/prefixes.csv'
    if parser.parse_args().collect:
        write(file,rows)
    assert read(file)==[{k:str(v) for k,v in row.items()} for row in rows]
    print('Verified greedy chains, saved digests and prefix timings for',len(rows),'rows')
