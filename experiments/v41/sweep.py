from pathlib import Path
import csv
from statistics import median
data=list(csv.DictReader((Path(__file__).parent/'out/sweep.csv').open()))
assert len(data)==72
for r in range(6):
    assert [int(t["position"]) for t in data if int(t["round"])==r]==list(range(12))
print("kernel block active_ms_per_token wall_ms_per_token faults")
for k in (25,39):
    for n in (1,2,4,5,8,16):
        rows=[t for t in data if int(t["kernel"])==k and int(t["block"])==n]
        assert [int(t["round"]) for t in rows]==list(range(6))
        print(k,n,*(round(median(float(r[c])*1000/(n*int(r['repeats'])) for r in rows),4)
                  for c in ('busy_s','wall_s')),sum(int(r["majflt"]) for r in rows))
