"""Combine paired rates, retain the first rounds and report a sensitivity check."""
from pathlib import Path
from statistics import median
import csv

out=Path(__file__).resolve().parent/'out'
def read(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))

assert read('layout.csv')[0]['state_sha256']==read('second_layout.csv')[0]['state_sha256']
rows=read('phases.csv')+read('second_phases.csv')
assert len(rows)==36 and all(int(r['tokens'])==16 for r in rows)
print('metric mode n median_tps median_paired_ratio wins range time_ratio')
for col,clock in [('active_tps','busy'),('wall_tps','wall')]:
    for omit in (False,True):
        for mode in ('control','shared','direct'):
            data=[r for r in rows if r['version']==mode and (not omit or int(r['run'])!=0)]
            vals=[float(r[col]) for r in data]
            time=sum(float(r[clock]) for r in data)
            if mode=='control':
                control=vals
                total=time
            ratios=[a/b for a,b in zip(vals,control,strict=True)]
            print(col,mode,len(data),f'{median(vals):.5f} {median(ratios):.5f}',sum(x>1 for x in ratios),
                  f'[{min(ratios):.5f},{max(ratios):.5f}] {total/time:.5f}')
