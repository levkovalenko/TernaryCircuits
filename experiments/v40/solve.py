"""One route per shape. Binary knapsack over the best compact and dense options."""
from pathlib import Path
from statistics import median
from fractions import Fraction
from collections import Counter
import csv
import sys
import itertools

root=Path(__file__).resolve().parent
out=root/"out"
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def shape(row):
    return int(row["rows"]),int(row["groups"])
counts=Counter(map(shape,read(root.parent/"v17/out/matrices.csv")))
names=["vnni17","block25","fast35","joint38","hybrid39"]
def solve(collect):
    raw=read(out/"calibration.csv")
    assert len(raw)==200 and len(counts)==8 and sum(counts.values())==401
    costs={}
    for s in sorted(counts):
        for i in range(5):
            samples=[r for r in raw if shape(r)==s and int(r["route"])==i]
            assert [int(r["round"]) for r in samples]==list(range(5))
            assert sorted(int(r["position"]) for r in samples)==list(range(5))
            assert all(float(r["busy_s"])>0 and int(r["repeats"])>=1 for r in samples)
            costs[s,i]=median(Fraction(r["busy_s"])/int(r["repeats"]) for r in samples)
    print("rows groups matrices",*names,"(median active ms per trace per matrix)")
    for s in sorted(counts):
        print(*s,counts[s],*(round(float(costs[s,i])*1000,3) for i in range(5)))
    print("major faults",sum(int(r["majflt"]) for r in raw))
    def best(s,options):
        return min(options,key=lambda i:costs[s,i])
    choices=[(best(s,[0,1]),best(s,[2,3,4])) for s in sorted(counts)]
    def score(p):
        return (sum(counts[s]*costs[s,i] for s,i in p.items()),
                sum(counts[s]*s[0]*s[1]*(34 if i<2 else 28) for s,i in p.items()))
    plans=[dict(zip(sorted(counts),indices)) for indices in itertools.product(*choices)]
    for label,budget in [("compact",5600000000),("auto40",6000000000),("free",6800000000)]:
        feasible=[p for p in plans if score(p)[1]<=budget]
        p=min(feasible,key=score)
        t,n=score(p)
        print(label,"bytes",n,"predicted kernel seconds",round(float(t),5),
              {names[i]:sum(counts[s] for s in p if p[s]==i) for i in sorted(set(p.values()))})
        plan="".join(f"{r} {g} {i}\n" for (r,g),i in p.items())
        dest=out/(label+".plan")
        if collect: dest.write_text(plan)
        assert dest.read_text()==plan
    v37={s:(2 if 17408 in (s[0],128*s[1]) else 0) for s in counts}
    t,n=score(v37)
    print("V37 layout without grouping, predicted kernel seconds and bytes",float(t),n)
if __name__=="__main__":
    solve("--collect" in sys.argv)
