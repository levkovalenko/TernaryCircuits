from statistics import median
import csv
from pathlib import Path
with (Path(__file__).parent/'out/kernels.csv').open() as f:
    data=list(csv.DictReader(f))
assert len(data)==72
print('pair layer mode CPU ms/pair wall ms/pair paired speed CPU % wins wall % wins major faults')
for pair,layer in [('ffn',0),('ffn',31),('ffn',63),('kv',31)]:
    group=[r for r in data if r['pair']==pair and int(r['layer'])==layer]
    assert len(group)==18
    def times(k,c):
        rows=[r for r in group if int(r['mode'])==k]
        assert [int(r['round']) for r in rows]==list(range(6))
        assert all((int(r['position'])+int(r['round']))%3==k for r in rows)
        return [1000*float(r[c])/(int(r['repeats'])*16) for r in rows]
    for k in range(3):
        avgs=[];changes=[]
        for c in ('busy_s','wall_s'):
            t=times(k,c)
            avgs.append(round(median(t),4))
            ratios=[100*(a/b-1) for a,b in zip(times(0,c),t)]
            changes.extend([round(median(ratios),2),sum(x>0 for x in ratios)])
        print(pair,layer,k,*avgs,*changes,sum(int(r['majflt']) for r in group if int(r['mode'])==k))
