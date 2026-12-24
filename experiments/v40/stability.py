"""Independent exact-cost DP and leave-one-round-out sensitivity of the plans."""
from fractions import Fraction
from statistics import median
from solve import counts,out,read,shape

raw=read(out/"calibration.csv")
shapes=sorted(counts)
budgets={"compact":5600000000,"auto40":6000000000,"free":6800000000}

def optimize(skip):
    # For equal cost prefer smaller allocations, then the lower route ID.
    states={0:(Fraction(0),())}
    for s in shapes:
        nxt={}
        for i in range(5):
            values=[Fraction(r["busy_s"])/int(r["repeats"]) for r in raw
                    if shape(r)==s and int(r["route"])==i and int(r["round"])!=skip]
            cost=counts[s]*median(values)
            size=counts[s]*s[0]*s[1]*(34 if i<2 else 28)
            for used,(old,plan) in states.items():
                entry=old+cost,plan+(i,)
                if used+size not in nxt or entry<nxt[used+size]:
                    nxt[used+size]=entry
        states=nxt
    return {name:min((t,n,p) for n,(t,p) in states.items() if n<=cap)
            for name,cap in budgets.items()}

base=optimize(None)
folds=[optimize(i) for i in range(5)]
for name,(t,n,p) in base.items():
    plan=tuple(int(line.split()[2]) for line in (out/f"{name}.plan").read_text().splitlines())
    assert p==plan
    print(name,"exact DP",round(float(t),5),n,"routes",p)
    for i,fold in enumerate(folds):
        alt=fold[name][2]
        changed=[s for s,a,b in zip(shapes,p,alt) if a!=b]
        print("omit",i,"changed shapes",len(changed),"matrices",sum(counts[s] for s in changed),"routes",alt)
