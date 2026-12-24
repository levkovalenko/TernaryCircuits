from pathlib import Path
import csv
from statistics import median
with (Path(__file__).parent/'out/bandwidth.csv').open() as f:
    data=list(csv.DictReader(f))
assert len(data)==40
print('kernel segments busy_s wall_s busy_GB/s wall_GB/s major_faults')
for tag in ('scan','base','streamF','fused'):
    for size in (1,1302):
        part=[r for r in data if r['kernel']==tag and int(r['segments'])==size]
        assert sorted(int(r['round']) for r in part)==list(range(5))
        seconds=[median(float(r[k]) for r in part) for k in ('busy_s','wall_s')]
        print(tag,size,*[round(x,4) for x in seconds],*[round(5.999616/x,3) for x in seconds],
              sum(int(r['majflt']) for r in part))
