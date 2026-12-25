"""Balanced order and matched comparisons over identical sets of 256 or 2048 calls."""
from pathlib import Path
from statistics import median
import csv

def report(filename,steps):
    print(steps,"inputs per matrix")
    with (Path(__file__).parent/'out'/filename).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==36
    modes = [(k,o) for k in ('v42','lut7','lut8') for o in ('repeat','stream')]
    for i,row in enumerate(rows):
        r,p = divmod(i,6)
        assert (int(row['round']),int(row['position']))==(r,p)
        assert (row['mode'],row['order'])==modes[(r+[0,1,5,2,4,3][p])%6]
        assert int(row['majflt'])>=0 and min(float(row[k]) for k in ('busy_s','wall_s'))>0
    print('major faults',sum(int(r['majflt']) for r in rows))
    for metric in ('busy_s','wall_s'):
        print(metric,'median ms per matrix, paired time / v42, wins, paired time / repeat')
        data = {(m,o):[1000*float(row[metric])/(32*steps) for row in rows
                       if (row['mode'],row['order'])==(m,o)] for m,o in modes}
        for m,o in modes:
            t = data[m,o]
            ratios = [x/y for x,y in zip(t,data['v42',o])]
            change = [x/y for x,y in zip(t,data[m,'repeat'])]
            print(m,o,f'{median(t):.4f}',f'{median(ratios):.4f}',sum(x<1 for x in ratios),f'{median(change):.4f}')


if __name__=="__main__":
    print("initial")
    report("initial8.csv",8)
    report("initial64.csv",64)
    print("repeat experiment")
    report("runs.csv",8)
    report("long.csv",64)
