"""Audit synchronized raw calls, token chains, prior controls and the run plan."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import re
import numpy as np
from plan import old, new, short, plan

root = Path(__file__).resolve().parent
out, cache = root/'out', root/'cache'
sys.path.insert(0, str(root.parent))
from v25.report import read, write
from v45.report import phase, validate_layout


def common(a, b):
    """Longest common contiguous subsequence, in token IDs."""
    dp = [0]*(len(b)+1)
    result = 0
    for x in a:
        dp = [0]+[v+1 if x == y else 0 for v,y in zip(dp,b)]
        result = max(result, max(dp))
    return result


def compare(file, values, collect):
    if collect:
        write(out/file, values)
    else:
        stored = read(out/file)
        assert stored == [{k:str(v) for k,v in row.items()} for row in values], file


def inputs(collect):
    seen, records = {}, []
    for name in old+new:
        data = (out/(name+'.ids')).read_bytes()
        ids = list(map(int,data.split()))
        assert len(ids) == (64 if name in short else 1000)
        assert all(0 <= i < 248320 for i in ids)
        if name in old:
            assert data == (root.parent/'v84/out'/(name+'.ids')).read_bytes()
        overlap = max((common(ids,s) for s in seen.values()),default=0)
        assert overlap < len(ids)
        records.append(dict(case=name,n=len(ids),sha256=sha256(data).hexdigest(),
                            max_shared_with_earlier=overlap))
        seen[name]=ids
    compare('inputs.csv',records,collect)


def audit(collect=False):
    expected = list(plan())
    assert (out/'plan.txt').read_text() == ''.join(
        ' '.join(map(str,(i,*rec)))+'\n' for i,rec in enumerate(expected))
    raw = read(out/'runs.csv')
    assert len({r['core'] for r in raw})==1
    assert [(r['mode'],r['run'],int(r['count'])) for r in raw[:2]] == [
        ('warm','-1',16),('warm','-1',1)]
    if collect:
        log=(cache/'bench.log').read_text()
        assert validate_layout('v42',log)==5999616000
        assert log.count('TC39 calls=401')==len(raw)
        assert [int(i) for i in re.findall(r'DONE,(\d+)',log)]==list(range(len(expected)))
        load=float(re.search(r'LOAD,([0-9.]+)',log).group(1))
        write(out/'startup.csv',[dict(load_wall_s=load,
              warm_wall_s=sum(float(r['wall']) for r in raw[:2]),
              warm_busy_s=sum(float(r['busy']) for r in raw[:2]))])
    else:
        saved=read(out/'checks.csv')
    inputs(collect)
    seen={(r['case'],int(r['pos'])):r['sha256'] for label in ('mixed','long')
          for r in read(root.parent/'v84/out'/f'{label}-checks.csv')
          if r['version']=='v71' and r['run']=='0'}
    checks, phases = [], []
    at=2
    for i,(suite,key,n,rep,arm,copy) in enumerate(expected):
        last=-1
        for label,start,counts in [('prefill',0,[64] if n==64 else [128]*7+[104]),
                                   ('decode',8,[1]*16)]:
            group=raw[at:at+len(counts)]
            assert len(group)==len(counts)
            at+=len(counts)
            for pos,(row,count) in enumerate(zip(group,counts),start):
                assert (row['mode'],int(row['run']),int(row['pos']),int(row['count'])) == (arm,i,pos,count)
                assert int(row['input'])==(last if start else -1)
                last=int(row['top'])
                assert 0<=last<248320
                if collect:
                    data=(cache/f'pair-{i}-{pos}.bin').read_bytes()
                    values=np.frombuffer(data,dtype='<f4')
                    assert len(values)==248320 and np.isfinite(values).all() and int(values.argmax())==last
                    digest=sha256(data).hexdigest()
                else:
                    digest=saved[len(checks)]['sha256']
                assert len(digest)==64 and seen.setdefault((key,pos),digest)==digest,(key,i,pos)
                checks.append(dict(run=i,case=key,pos=pos,top=last,sha256=digest))
            phases.append(dict(suite=suite,case=key,length=n,rep=rep,copy=copy,
                               **phase(arm,i,label,group)))
    assert at==len(raw)
    compare('checks.csv',checks,collect)
    compare('phases.csv',phases,collect)
    print(f'{len(expected)} runs, {len(checks)} logit vectors, {len(phases)} phases, {len(seen)} distinct case/position pairs')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    audit(parser.parse_args().collect)
