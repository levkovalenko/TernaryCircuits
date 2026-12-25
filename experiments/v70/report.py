"""Recompute paired rates per prefix and compare all final-position logits."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import sys
root=Path(__file__).resolve().parent
cache,out=root/'cache',root/'out'
sys.path.insert(0,str(root.parent))
from v45.report import phase,read,write

def main(collect):
    modes=['v46','pad2','tensor']
    rows=read(out/'runs.csv')
    plan=[(m,-1,0) for m in modes]
    plan+=[(modes[(r+(p if r<3 else 2-p))%3],r,(r+j)%2)
           for r in range(6) for j in range(2) for p in range(3)]
    assert len(rows)==len(plan)==39 and len({r['core'] for r in rows})==1
    if collect:
        log=(cache/'bench.log').read_text()
        assert log.count('TC39 calls=401')==39
        actual=[s.split('PACK39,')[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        weights=read(root.parent/'v17/out/matrices.csv')
        assert len(actual)==401 and sorted(actual)==sorted(
            [w['name'],'5',str(30*int(w['rows'])*int(w['groups']))] for w in weights)
        assert (cache/'pair.ids').read_bytes()==(root.parent/'v58/out/prompt.ids').read_bytes()
    else:
        saved=read(out/'checks.csv')
    seen={}
    checks,phases=[],[]
    for i,(name,run,pos) in enumerate(plan):
        r=rows[i]
        n=pos+31
        assert (r['mode'],int(r['run']),int(r['pos']),int(r['count']))==(name,run,pos,n)
        if run<0: continue
        if collect:
            data=(cache/f'pair-{name}-{run}-{pos}.bin').read_bytes()
            assert len(data)==248320*4
            digest=sha256(data).hexdigest()
        else:
            digest=saved[len(checks)]['sha256']
        assert len(digest)==64 and seen.setdefault(n,(digest,r['top']))==(digest,r['top'])
        checks.append(dict(mode=name,run=run,tokens=n,top=r['top'],sha256=digest))
        phases.append(phase(name,run,'prefill',[r]))
    assert seen[31][0]!=seen[32][0]
    for n in (31,32):
        print(n,'tokens, median throughput, range, paired speed ratio and wins vs v46')
        for metric in ('active_tps','wall_tps'):
            for name in modes:
                series=[p[metric] for p in phases if p['version']==name and p['tokens']==n]
                assert len(series)==6
                if name=='v46': base=series
                ratios=[a/b for a,b in zip(series,base)]
                print(metric,name,f'{median(series):.5f} [{min(series):.5f},{max(series):.5f}]',
                      f'{median(ratios):.5f} [{min(ratios):.5f},{max(ratios):.5f}]',sum(x>1 for x in ratios))
                if name=='pad2':
                    pad=series
            ratios=[a/b for a,b in zip(series,pad)]
            print('tensor / pad2',f'{median(ratios):.5f} [{min(ratios):.5f},{max(ratios):.5f}]',sum(x>1 for x in ratios))
    print('major faults',sum(x['majflt'] for x in phases))
    print(len(checks),'logit vectors verified')
    for file,items in [('checks',checks),('phases',phases)]:
        path=out/f'{file}.csv'
        if collect: write(path,items)
        else: assert read(path)==[{k:str(v) for k,v in row.items()} for row in items]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    main(parser.parse_args().collect)
