"""Follow-up only. Test a half-size accumulator stripe on previously unused matrices."""
from collections import Counter
from statistics import median
from analyze import HERE, layout, read

arms = ("rev4", "wide32", "wide16")
shapes = layout()[0]
existing = {r["matrix"] for name in ("sweep","late") for r in read(HERE / f"out/{name}.csv")}
for label, layers in (("middle", ("30","31")), ("confirm", ("14","15"))):
    print(label)
    rows = read(HERE / f"out/{label}.csv")
    trials = {}
    names = {}
    for r in rows:
        m,g,n,i,j = (int(r[k]) for k in ("rows","ng","n","round","position"))
        assert float(r["wall"])>0 and int(r["majflt"])>=0
        assert n==256 and int(r["values"])==n*m and (m,g) in shapes
        assert r["matrix"] not in existing and r["matrix"].split(".")[1] in layers
        assert names.setdefault((m,g),r["matrix"]) == r["matrix"]
        assert i in range(6) and j in range(3)
        arm = arms[(i//2+(2-j if i%2 else j))%3]
        assert r["kernel"]==arm and (m,g,i,arm) not in trials
        trials[m,g,i,arm] = float(r["wall"])
    assert len(trials)==126 and len(set(names.values()))==7
    print("Checked",sum(int(r["values"]) for r in rows),"outputs")
    totals = [Counter() for _ in range(6)]
    for (m,g),count in sorted(shapes.items()):
        for i, t in enumerate(totals):
            for arm in arms:
                t[arm] += count*trials[m,g,i,arm]
    for a,b in (("wide32","rev4"),("wide16","rev4"),("wide16","wide32")):
        gains = [100*(t[b]/t[a]-1) for t in totals]
        print(a,b,"median min max wins",*(f"{v:+.3f}" for v in (median(gains),min(gains),max(gains))),
              sum(x>0 for x in gains))
    print("Sensitivity analysis, sums of within-shape medians")
    robust = Counter()
    for (m,g),count in sorted(shapes.items()):
        costs = {arm:median(trials[m,g,i,arm] for i in range(6)) for arm in arms}
        for arm in arms:
            robust[arm] += count*costs[arm]
        print(names[m,g],"wide16 vs rev4",f"{100*(costs['rev4']/costs['wide16']-1):+.3f}")
    for a,b in (("wide32","rev4"),("wide16","rev4"),("wide16","wide32")):
        print(a,b,f"{100*(robust[b]/robust[a]-1):+.3f}")
    existing.update(names.values())
