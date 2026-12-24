"""Recompute synchronized CPU and wall rates. Compare each logit vector with v45."""
from pathlib import Path
from statistics import median
import argparse
import hashlib
import sys
root=Path(__file__).resolve().parent
cache=root/'cache'
out=root/'out'
sys.path.insert(0,str(root.parent))
from v25.report import read, write

PP=('base','b32F','b32')
TG=('base','streamF','fused','S12','F8')
CLOCKS=('busy','wall','steal','idle','queue','irq','cpu','process')

def expected():
    for run in range(9):
        for pos in range(8):
            yield 'prefill',PP[(run+run//3)%3],run,pos
        if not run:
            for trial in range(25):
                for pos in range(8,24):
                    yield 'decode',TG[(trial*2+trial//5)%5],trial,pos

def summarize(phases,stage,order):
    print(stage,'median [min,max] in tokens/s, median seconds, total major faults')
    rows=[r for r in phases if r['stage']==stage]
    for tag in order:
        part=[r for r in rows if r['mode']==tag]
        if not part:
            continue
        print(tag,len(part),'runs',sum(int(r['major']) for r in part),'faults')
        for k in ('busy','wall'):
            vals=[r['count']/r[k] for r in part]
            seconds=median(r[k] for r in part)
            print(k,f'{median(vals):.4f} [{min(vals):.4f},{max(vals):.4f}] {seconds:.4f}s')
            if tag=='base':
                continue
            base={r['round']:r for r in rows if r['mode']=='base'}
            paired=[100*(base[r['round']][k]/r[k]-1) for r in part if r['round'] in base]
            if paired:
                print('paired %',round(median(paired),3),'wins',sum(v>0 for v in paired),'/',len(paired))

def phase(stage,run,mode,rows):
    count=sum(int(r['count']) for r in rows)
    d={k:round(sum(float(r[k]) for r in rows),9) for k in CLOCKS}
    assert d['busy']>0 and d['wall']>0
    return dict(stage=stage,round=run//(3 if stage=='prefill' else 5),run=run,mode=mode,
                count=count,active_tps=count/d['busy'],wall_tps=count/d['wall'],
                major=sum(int(r['majflt']) for r in rows),**d)

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--collect',action='store_true')
    group.add_argument('--progress',action='store_true')
    args=parser.parse_args()
    live=args.collect or args.progress
    rows=read(out/'runs.csv')
    if args.progress and len(rows)<2:
        print('warming up')
        return
    assert len({r['core'] for r in rows})==1
    assert [(r['run'],r['pos'],r['count']) for r in rows[:2]]==[('-1','0','16'),('-1','1','1')]
    rows=rows[2:]
    assert len(rows)<=472 and (args.progress or len(rows)==472)
    ref={int(r['pos']):r for r in read(root.parent/'v45/out/checks.csv')
         if r['version']=='v42' and r['run']=='0'}
    assert len(ref)==24
    if live:
        assert (cache/'all.ids').read_bytes()==(root.parent/'v45/out/prompt.ids').read_bytes()
        log=(cache/'bench.log').read_text()
        actual=[s.split("PACK39,")[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        weights=read(root.parent/'v17/out/matrices.csv')
        target=[[r['name'],'5',str(30*int(r['rows'])*int(r['groups']))] for r in weights]
        assert len(actual)==401 and sorted(actual)==sorted(target)
        if args.collect:
            assert log.count('TC39 calls=401')==474
            assert log.count('SNAPSHOT,')==1 and log.count('PEAK_KIB,')==9
    else:
        saved=read(out/'checks.csv')
        assert len(saved)==472
    checks,phases,tail=[],[],[]
    for i,((stage,mode,run,pos),r) in enumerate(zip(expected(),rows)):
        assert (mode,run,pos)==(r['mode'],int(r['run']),int(r['pos']))
        assert int(r['count'])==(128 if stage=='prefill' else 1)
        assert r['input']==('-1' if pos<8 else ref[pos-1]['top'])
        assert r['top']==ref[pos]['top']
        if live:
            data=(cache/f'all-{run}-{pos}.bin').read_bytes()
            assert len(data)==248320*4
            digest=hashlib.sha256(data).hexdigest()
        else:
            digest=saved[i]['sha256']
        assert digest==ref[pos]['sha256'], (stage,mode,run,pos)
        checks.append(dict(stage=stage,mode=mode,run=run,pos=pos,sha256=digest))
        if pos==7:
            phases.append(phase(stage,run,mode,rows[i-7:i+1]))
        if pos==23:
            phases.append(phase(stage,run,mode,rows[i-15:i+1]))
            tail.append(phase(stage,run,mode,rows[i-14:i+1]))
    print(len(checks),'logit vectors equal v45')
    summarize(phases,'prefill',PP)
    summarize(phases,'decode',TG)
    if args.progress:
        return
    assert len(phases)==34 and len(tail)==25
    print('decode steps 2..16')
    summarize(tail,'decode',TG)
    for name,data in [('phases',phases),('checks',checks),('tails',tail)]:
        path=out/f'{name}.csv'
        if args.collect:
            write(path,data)
        else:
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
if __name__=='__main__':
    main()
