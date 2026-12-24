"""Model linear kernel time using the actual counts of each shape."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv
root=Path(__file__).resolve().parent

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def estimate(decode=False, filename='sweep.csv'):
    data=read(root.parent/('v47' if decode else 'v46')/'out'/filename)
    weights=read(root.parent/'v17/out/matrices.csv')
    group=lambda r:(int(r['rows']),int(r['groups']))
    counts=Counter(group(r) for r in weights if decode or not (r['name']=='output.weight' or r['name'].startswith('blk.63.ffn_')))
    assert sum(counts.values())==(401 if decode else 397)
    values=defaultdict(list)
    for r in data:
        size=group(r)
        key=r['kernel'] if decode else (int(r['block']),int(r['share']))
        values[key,size].append(r)
    keys=sorted({k for k,s in values})
    methods=8 if decode else (9 if filename=='extra.csv' else 13)
    rounds=5 if decode else 3
    assert len(keys)==methods and len(data)==len(counts)*rounds*methods
    assert all(int(r['repeats'])>=1 and float(r['wall_s'])>0 for r in data)
    assert len({(group(r),r['round'],r['position']) for r in data})==len(data)
    print('shapes',dict(counts),'major faults',sum(int(r['majflt']) for r in data))
    for k in keys:
        samples=[values[k,s] for s in counts]
        assert all(sorted(int(r["round"]) for r in rr)==list(range(rounds)) for rr in samples)
        def aggregate(clock):
            return sum(count*median(float(r[clock])/int(r['repeats']) for r in rr) for rr,count in zip(samples,counts.values()))
        print(k,'busy,wall seconds',*(round(aggregate(clock),5) for clock in ('busy_s','wall_s')))
if __name__=='__main__':
    import sys
    if '--decode' in sys.argv:
        estimate(True)
    else:
        estimate(filename='extra.csv' if '--extra' in sys.argv else 'sweep.csv')
