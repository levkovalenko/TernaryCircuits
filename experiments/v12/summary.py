"""Paired totals. One observation is an input group, never one output row."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SEEDS = (13,37,101)
CONTROLS = ("columns","rows","signs")
METRICS = ("naive","dictionary","pre_savings","triples","before_residual",
           "residual_savings","ops")


def read():
    groups = defaultdict(dict)
    for name,blocks in (("block0",[0]),("holdout",[31,63])):
        with (HERE/"out"/f"{name}.csv").open() as f:
            for row in csv.DictReader(f):
                b,k,g = int(row["block"]),row["kind"],int(row["group"])
                assert b in blocks and row["depth"]=="7"
                group = groups[b,k,g]
                key = row["control"],int(row["seed"])
                assert key not in group
                r = {t:int(row[t]) for t in METRICS}
                assert r["before_residual"]-r["residual_savings"]==r["ops"]
                assert 0<r["ops"]<=r["naive"] and r["residual_savings"]>=0
                group[key] = r
    assert groups.keys()=={(b,k,g) for b in (0,31,63) for k,indices in
                           (("pair",range(0,40,10)),("down",range(0,136,17))) for g in indices}
    for group in groups.values():
        assert group.keys()=={("real",0)} | {(n,s) for n in CONTROLS for s in SEEDS}
        assert len({r["naive"] for r in group.values()})==1
    return groups


def report(groups):
    real = [g["real",0] for g in groups]
    total = sum(r["ops"] for r in real)
    naive = sum(r["naive"] for r in real)
    print(f"n={len(real)} naive={naive} real={total} ratio={naive/total:.5f}")
    for name in CONTROLS:
        def diff(g,t):
            return sum(g[name,s][t]-g["real",0][t] for s in SEEDS)
        delta = [diff(g,"ops") for g in groups]
        by_seed = [sum(g[name,s]["ops"] for g in groups)-total for s in SEEDS]
        assert sum(delta)==sum(by_seed)
        pct = [100*d/(3*r["ops"]) for d,r in zip(delta,real)]
        win = sum(d>0 for d in delta)
        ties = sum(d==0 for d in delta)
        print(f"{name} mean_delta={sum(delta)/3:+.2f} pct={100*sum(delta)/(3*total):+.5f} "
              f"wins={win} ties={ties} median_pct={median(pct):+.5f} "
              f"median_abs_pct={median(map(abs,pct)):.5f} seed_delta={by_seed}")
        if len(groups)==36:
            print("  mean differences",*(f"{t}={sum(diff(g,t) for g in groups)/3:+.2f}"
                                         for t in METRICS))
    best = [min(g["real",0]["ops"],*(g["columns",s]["ops"] for s in SEEDS))
            for g in groups]
    improved = sum(v<r["ops"] for v,r in zip(best,real))
    print(f"best relabel: ops={sum(best)} saved={total-sum(best)} "
          f"pct={100*(total-sum(best))/total:.5f} improved={improved}")


def replacements(groups):
    old = {}
    saved = {}
    for name in ("block0.csv","holdout.csv"):
        with (HERE.parent/"v10/out"/name).open() as f:
            for r in csv.DictReader(f):
                if r["level"]=="2":
                    old[int(r["block"]),r["kind"],int(r["group"])] = int(r["ops"])
        with (HERE/"out"/("relabel-"+name)).open() as f:
            for r in csv.DictReader(f):
                key = int(r["block"]),r["kind"],int(r["group"])
                variant = r["control"],int(r["seed"])
                assert key not in saved and variant[0] in ("real","columns")
                assert sorted(map(int,r["permutation"].split()))==list(range(128))
                assert r["depth"]=="7" and int(r["v10"])==old[key]
                assert int(r["ops"])==groups[key][variant]["ops"]
                assert old[key]-int(r["ops"])==int(r["saved"])>0
                saved[key] = int(r["saved"])
    assert len(old)==528
    for key,group in groups.items():
        best = min(r["ops"] for (variant,_),r in group.items()
                   if variant in ("columns","real"))
        assert saved.get(key,0)==max(0,old[key]-best)
    for b in (0,31,63):
        baseline = sum(v for key,v in old.items() if key[0]==b)
        changes = [v for key,v in saved.items() if key[0]==b]
        print(f"block={b} v10={baseline} new={baseline-sum(changes)} "
              f"saved={sum(changes)} improved={len(changes)}/12 tested, 164 untouched")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    groups = read()
    for block in (None,0,31,63):
        for kind in (None,"pair","down"):
            print(f"block={'all' if block is None else block} kind={kind or 'all'}",end=" ")
            report([v for (b,k,g),v in groups.items()
                    if block in (None,b) and kind in (None,k)])
    replacements(groups)
