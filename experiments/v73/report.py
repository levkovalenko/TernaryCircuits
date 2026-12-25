from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v45.report import phase,read,write

def main(collect,progress,second):
    cache,out=root/'cache',root/'out'
    prefix='second_' if second else ''
    if second: cache=cache/'replica'
    source=root.parent/'v58/out'
    reference={int(r['pos']):r for r in read(source/'checks.csv') if r['version']=='v46' and r['run']=='0'}
    ids=list(map(int,(source/'continuation.ids').read_text().splitlines()))
    modes=['control','shared','direct']
    plan=[(k,-1,8) for k in modes]
    plan+=[(modes[(r+(p if r<3 else 2-p))%3],r,j)
           for r in range(6) for p in range(3) for j in range(8,24)]
    rows=read(out/f'{prefix}runs.csv')
    assert len({r['core'] for r in rows})==1
    assert len(rows)==len(plan)==291 or progress
    if collect or progress:
        assert (cache/'pair.ids').read_bytes()==(source/'prompt.ids').read_bytes()
        log=(cache/'bench.log').read_text()
        actual=[s.split('PACK39,')[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        weights=read(root.parent/'v17/out/matrices.csv')
        assert len(actual)==401 and sorted(actual)==sorted(
            [w['name'],'5',str(30*int(w['rows'])*int(w['groups']))] for w in weights)
        if not progress:
            assert log.count('TC39 calls=401')==291
            state=(root.parent/'v71/cache/context.bin').read_bytes()
            layout=[dict(state_bytes=len(state),state_sha256=sha256(state).hexdigest(),
                         peak_kib=int(next(s.split(',')[1] for s in log.splitlines() if s.startswith('PEAK_KIB,'))))]
    else:
        saved=read(out/f'{prefix}checks.csv')
        layout=read(out/f'{prefix}layout.csv')
    checks,phases=[],[]
    for i,r in enumerate(rows):
        mode,run,j=plan[i]
        assert (r['mode'],int(r['run']),int(r['pos']),int(r['count']))==(mode,run,j,1)
        assert int(r['input'])==ids[j-8] and r['top']==reference[j]['top']
        if run<0: continue
        if collect or progress:
            data=(cache/f'pair-{mode}-{run}-{j}.bin').read_bytes()
            assert len(data)==248320*4
            digest=sha256(data).hexdigest()
        else:
            digest=saved[len(checks)]['sha256']
        assert digest==reference[j]['sha256']
        checks.append(dict(mode=mode,run=run,pos=j,sha256=digest))
        if j==23:
            phases.append(phase(mode,run,'decode',rows[i-15:i+1]))
    print(len(checks),'logit vectors equal v58/v46')
    for key in ('active_tps','wall_tps'):
        print(key,'median [range], paired ratio [range], wins vs control')
        for mode in modes:
            vals=[r[key] for r in phases if r['version']==mode]
            if not vals: continue
            if mode=='control': base=vals
            ratio=[a/b for a,b in zip(vals,base)]
            def line(xs):
                return f'{median(xs):.5f} [{min(xs):.5f},{max(xs):.5f}]'
            if ratio: print(mode,len(vals),line(vals),line(ratio),sum(x>1 for x in ratio))
    if progress: return
    print('major faults',sum(x['majflt'] for x in phases))
    print('state',layout[0]['state_sha256'])
    for file,items in [('checks',checks),('phases',phases),('layout',layout)]:
        path=out/f'{prefix}{file}.csv'
        if collect: write(path,items)
        else: assert read(path)==[{k:str(v) for k,v in row.items()} for row in items]

if __name__=='__main__':
    parser=ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--collect',action='store_true')
    group.add_argument('--progress',action='store_true')
    parser.add_argument('--second',action='store_true')
    args=parser.parse_args()
    main(args.collect,args.progress,args.second)
