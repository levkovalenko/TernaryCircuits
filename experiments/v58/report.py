"""Audit the 1000+16 traces and compare a common prefix on the unmodified engine."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
import numpy as np

root = Path(__file__).resolve().parent
cache,out = root/'cache',root/'out'
sys.path.insert(0,str(root.parent))
from v45.report import phase, read, write

widths = {'stock':28,'v46':30,'v49':28,'v57':28}
matrices = read(root.parent/'v17/out/matrices.csv')


def progress():
    for name in widths:
        path = out/f'{name}.csv'
        if not path.exists():
            continue
        rows = read(path)[2:]
        for label,part in [('prefill',rows[:8]),('decode',rows[8:])]:
            if part:
                result = phase(name,0,label,part)
                print(name,label,result['tokens'],'tokens',
                      *(f'{k}={result[k]:.4f}' for k in ('active_tps','wall_tps','wall','steal')))


def layout(name,prompt):
    log = (cache/f'{name}.log').read_text()
    assert (cache/f'{name}.ids').read_bytes()==prompt
    assert (cache/f'{name}.txt').read_bytes()==(cache/'stock.txt').read_bytes()
    rss = [int(s.split(',')[2]) for s in log.splitlines() if s.startswith('RSS,')]
    assert len(rss)==5
    lines = log.splitlines()
    packed = [s.split('PACK39,')[1].split(',') for s in lines if 'PACK39,' in s]
    if name=='stock':
        assert not packed and 'TC39 calls' not in log
    else:
        expected = [[r['name'],'5',str(int(r['groups'])*int(r['rows'])*widths[name])] for r in matrices]
        assert len(packed)==401 and sorted(packed)==sorted(expected)
        assert log.count('TC39 calls=401')==90
    return dict(version=name,peak_kib=max(rss),load_s=next(s.split(',')[1] for s in lines if s.startswith('LOAD,')),
                state_bytes=next(s.split(',')[1] for s in lines if s.startswith('SNAPSHOT,')),
                prompt_sha256=sha256(prompt).hexdigest())


def logits(name,run,pos,top):
    data = (cache/f'{name}-{run}-{pos}.bin').read_bytes()
    v = np.frombuffer(data,dtype='<f4')
    assert v.size==248320 and np.isfinite(v).all() and int(v.argmax())==top
    return sha256(data).hexdigest(),v.astype(np.float64)


def discrepancy(name,pos,ref,v):
    delta = np.abs(ref-v)
    cosine = np.dot(ref,v)/(np.linalg.norm(ref)*np.linalg.norm(v))
    return dict(version=name,pos=pos,stock_top=int(ref.argmax()),top=int(v.argmax()),
                mae=float(delta.mean()),max_abs=float(delta.max()),cosine=float(cosine))


def summary(phases,diffs):
    for label in ('prefill','decode'):
        print(label,'tokens/s, median [min, max], ratio to stock')
        baseline = {}
        for name in widths:
            rows = [r for r in phases if r['version']==name and r['phase']==label]
            assert len(rows)==(1 if label=='prefill' else 5)
            for k in ('active_tps','wall_tps'):
                rates = [r[k] for r in rows]
                mid = median(rates)
                ratio = mid/baseline.setdefault(k,mid)
                print(f'{name} {k} {mid:.4f} [{min(rates):.4f}, {max(rates):.4f}] {ratio:.4f}x')
            print('median seconds',*(f'{k}={median(r[k] for r in rows):.3f}' for k in ('busy','wall','steal')),
                  'total major faults',sum(r['majflt'] for r in rows))
    for name in list(widths)[1:]:
        part = [r for r in diffs if r['version']==name]
        equal = [r['top']==r['stock_top'] for r in part]
        print(name,'vs stock top1',sum(equal),'/24, continuation',sum(equal[7:23]),'/16',
              'min cosine',f"{min(float(r['cosine']) for r in part):.8f}",
              'max abs',f"{max(float(r['max_abs']) for r in part):.6f}")


def main(collect):
    prompt = ((cache/'stock.ids') if collect else (out/'prompt.ids')).read_bytes()
    assert len(prompt.splitlines())==1000 and all(0<=int(x)<248320 for x in prompt.splitlines())
    continuation = list(map(int,(out/'continuation.ids').read_text().splitlines()))
    assert len(continuation)==16 and not set(continuation)&{248044,248046,248063,248064,248065}
    phases,checks,meta,diffs = [],[],[],[]
    stock_logits,stock_tops,seen = {},{},{}
    core = None
    if not collect:
        saved = read(out/'checks.csv')
        meta = read(out/'layout.csv')
        diffs = read(out/'differences.csv')
        assert len(meta)==4 and len(diffs)==72 and len(saved)==352
    for index,name in enumerate(widths):
        rows = read(out/f'{name}.csv')
        core = core or rows[0]['core']
        assert len(rows)==90 and all(r['mode']==name and r['core']==core for r in rows)
        assert [(r['run'],r['count']) for r in rows[:2]]==[('-1','16'),('-1','1')]
        rows = rows[2:]
        if collect:
            meta.append(layout(name,prompt))
        assert meta[index]['version']==name and meta[index]['prompt_sha256']==sha256(prompt).hexdigest()
        phases.append(phase(name,0,'prefill',rows[:8]))
        for i,r in enumerate(rows):
            run,pos = (0,i) if i<8 else (int((i-8)//16),8+(i-8)%16)
            assert (int(r['run']),int(r['pos']))==(run,pos)
            assert int(r['count'])==(128 if pos<7 else 104 if pos==7 else 1)
            assert int(r['input'])==(-1 if pos<8 else continuation[pos-8])
            top = int(r['top'])
            if collect:
                digest,values = logits(name,run,pos,top)
            else:
                digest = saved[len(checks)]['sha256']
            key = (name=='stock',pos)
            assert len(digest)==64 and seen.setdefault(key,(digest,top))==(digest,top)
            checks.append(dict(version=name,run=run,pos=pos,top=top,sha256=digest))
            if run==0:
                if name=='stock':
                    stock_tops[pos] = top
                    if 7<=pos<23:
                        assert continuation[pos-7]==top
                    if collect:
                        stock_logits[pos] = values
                else:
                    if collect:
                        diffs.append(discrepancy(name,pos,stock_logits[pos],values))
                    d = diffs[24*(index-1)+pos]
                    assert (d['version'],int(d['pos']),int(d['stock_top']),int(d['top']))==(name,pos,stock_tops[pos],top)
            if pos==23:
                phases.append(phase(name,run,'decode',rows[i-15:i+1]))
    assert len(seen)==48
    for label,data in [('phases',phases),('checks',checks),('layout',meta),('differences',diffs)]:
        path = out/f'{label}.csv'
        if collect:
            write(path,data)
        else:
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
    if collect:
        (out/'prompt.ids').write_bytes(prompt)
        (out/'prompt.txt').write_bytes((cache/'stock.txt').read_bytes())
    summary(phases,diffs)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--collect',action='store_true')
    group.add_argument('--progress',action='store_true')
    args = parser.parse_args()
    if args.progress:
        progress()
    else:
        main(args.collect)
