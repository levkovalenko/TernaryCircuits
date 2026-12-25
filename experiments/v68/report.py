"""Audit each paired chunk against the original V58 v46 logit hashes."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from v45.report import phase,read,write


def analyze(root,names,width,passes,collect=False,progress=False):
    cache,out=root/'cache',root/'out'
    source=here.parent/'v58/out'
    reference={int(r['pos']):r for r in read(source/'checks.csv') if r['version']=='v46' and r['run']=='0'}
    continuation=list(map(int,(source/'continuation.ids').read_text().splitlines()))
    assert len(reference)==24 and len(continuation)==16
    expected=[(k,-1,j,16 if not j else 1) for k in names for j in range(2)]
    expected+=[(names[(r+j+p)%2],r,j,128 if j<7 else 104)
               for r in range(passes) for j in range(8) for p in range(2)]
    expected+=[(names[(r+p)%2],r,j,1) for r in range(6) for p in range(2) for j in range(8,24)]
    raw=read(out/'runs.csv')
    if not progress:
        assert len(raw)==len(expected)
    assert len({r['core'] for r in raw})==1
    if collect or progress:
        assert (cache/'pair.ids').read_bytes()==(source/'prompt.ids').read_bytes()
        log=(cache/'bench.log').read_text()
        actual=[s.split('PACK39,')[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        matrices=read(here.parent/'v17/out/matrices.csv')
        packed=[[m['name'],'5',str(width*int(m['rows'])*int(m['groups']))] for m in matrices]
        assert len(actual)==401 and sorted(actual)==sorted(packed)
        if not progress:
            assert log.count('TC39 calls=401')==len(expected)
            peak=int(next(s.split(',')[1] for s in log.splitlines() if s.startswith('PEAK_KIB,')))
    else:
        saved=read(out/'checks.csv')
        peak=int(read(out/'layout.csv')[0]['peak_kib'])
    checks,phases=[],[]
    groups={}
    for i,r in enumerate(raw):
        name,run,j,n=expected[i]
        assert (r['mode'],int(r['run']),int(r['pos']),int(r['count']))==(name,run,j,n)
        if run<0:
            continue
        assert int(r['input'])==(-1 if j<8 else continuation[j-8])
        assert r['top']==reference[j]['top']
        if collect or progress:
            data=(cache/f'pair-{name}-{run}-{j}.bin').read_bytes()
            assert len(data)==248320*4
            digest=sha256(data).hexdigest()
        else:
            digest=saved[len(checks)]['sha256']
        assert digest==reference[j]['sha256'], (name,run,j)
        checks.append(dict(mode=name,run=run,pos=j,sha256=digest))
        group=groups.setdefault((name,run,'prefill' if j<8 else 'decode'),[])
        group.append(r)
        if j==7 or j==23:
            phases.append(phase(name,run,'prefill' if j==7 else 'decode',group))
    print(len(checks),'logit vectors equal v58/v46')
    for label in ('prefill','decode'):
        for name in names:
            vals=[r for r in phases if r['version']==name and r['phase']==label]
            if not vals:
                continue
            print(name,label,'median [min,max] tokens/s')
            for k in ('active_tps','wall_tps'):
                v=[r[k] for r in vals]
                print(k,f'{median(v):.5f} [{min(v):.5f},{max(v):.5f}]')
            print('seconds busy/wall',[(r['busy'],round(r['wall'],3)) for r in vals],
                  'major faults',sum(r['majflt'] for r in vals))
    for label in ('busy','wall'):
        for n in (128,104,1000):
            pairs=[]
            for r in range(passes):
                chunks=[groups.get((name,r,'prefill'),[]) for name in names]
                if n==1000:
                    if all(len(c)==8 for c in chunks):
                        pairs.append(tuple(sum(float(v[label]) for v in c) for c in chunks))
                else:
                    pairs.extend((float(a[label]),float(b[label])) for a,b in zip(*chunks) if int(a['count'])==n)
            if pairs:
                a,b=map(sum,zip(*pairs))
                print(label,n,'pairs',len(pairs),'wins',sum(x>y for x,y in pairs),
                      'total_s',round(a,4),round(b,4),'throughput_ratio',f'{a/b:.5f}')
    if progress:
        return
    assert len(phases)==2*(passes+6)
    weight_bytes=sum(width*int(m['rows'])*int(m['groups']) for m in read(here.parent/'v17/out/matrices.csv'))
    layout=[dict(core=raw[0]['core'],weight_bytes=weight_bytes,peak_kib=peak,
                 prompt_sha256=sha256((source/'prompt.ids').read_bytes()).hexdigest())]
    for key,values in [('checks',checks),('phases',phases),('layout',layout)]:
        path=out/f'{key}.csv'
        if collect:
            write(path,values)
        else:
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in values]


def cli(root,names,width,passes):
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--collect',action='store_true')
    group.add_argument('--progress',action='store_true')
    analyze(root,names,width,passes,**vars(parser.parse_args()))


if __name__=='__main__':
    cli(here,['v46','v68'],30,2)
