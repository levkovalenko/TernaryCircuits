"""Audit the V49 measurements directly against V45 on a full 1024+16 trace."""
from pathlib import Path
import sys
import hashlib
root=Path(__file__).resolve().parent
cache=root/'cache'
out=root/'out'
sys.path.insert(0,str(root.parent))
from v45.report import phase, show, read, write

def main():
    live='--collect' in sys.argv or '--progress' in sys.argv
    partial='--progress' in sys.argv
    rows=read(out/'runs.csv')
    if partial and len(rows)<2: return
    assert len({r['core'] for r in rows})==1
    assert [(r['run'],r['count']) for r in rows[:2]]==[('-1','16'),('-1','1')]
    rows=rows[2:]
    assert len(rows)<=72 and (partial or len(rows)==72)
    refs=[r for r in read(root.parent/'v45/out/checks.csv') if r['version']=='v42' and r['run']=='0']
    sizes={r['name']:28*int(r['rows'])*int(r['groups']) for r in read(root.parent/'v17/out/matrices.csv')}
    if live:
        assert (cache/'all.ids').read_bytes()==(root.parent/'v45/out/prompt.ids').read_bytes()
        log=(cache/'bench.log').read_text()
        packed=[s.split("PACK39,")[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        assert sorted(packed)==sorted([n,'5',str(z)] for n,z in sizes.items())
        peaks=[int(s.split(',')[2]) for s in log.splitlines() if s.startswith('PEAK_KIB,')]
        if not partial:
            assert log.count('TC39 calls=401')==74 and len(peaks)==3
    else:
        saved=read(out/'checks.csv')
        peaks=[int(r['peak_kib']) for r in read(out/'memory.csv')]
        assert len(peaks)==3 and len(saved)==72
    checks,phases=[],[]
    for i,r in enumerate(rows):
        run,pos=divmod(i,24)
        assert r['mode']=='auto40' and (int(r['run']),int(r['pos']),int(r['count']))==(run,pos,128 if pos<8 else 1)
        assert r['input']==('-1' if pos<8 else refs[pos-1]['top'])
        assert r['top']==refs[pos]['top']
        if live:
            data=(cache/f'all-{run}-{pos}.bin').read_bytes()
            assert len(data)==248320*4
            digest=hashlib.sha256(data).hexdigest()
        else:
            digest=saved[i]['sha256']
        assert digest==refs[pos]['sha256']
        checks.append(dict(run=run,pos=pos,sha256=digest))
        if pos==23:
            phases.append(phase('v49',run,'prefill',rows[i-23:i-15]))
            phases.append(phase('v49',run,'decode',rows[i-15:i+1]))
            if live and not partial:
                assert (cache/f'all-{run}.txt').read_bytes()==(root.parent/'v45/out/greedy.txt').read_bytes()
    print(len(checks),'vectors equal v45',len(sizes),'matrices',sum(sizes.values()),'bytes, peak KiB',max(peaks,default=0))
    if phases: show(phases,'v49')
    if partial: return
    for name,data in [('phases',phases),('checks',checks),('memory',[dict(run=i,peak_kib=x) for i,x in enumerate(peaks)])]:
        path=out/f'{name}.csv'
        if live: write(path,data)
        else: assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
if __name__=='__main__': main()
