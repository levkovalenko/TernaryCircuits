"""Audit per-token records. The CPU metric is a per-vCPU estimate, not wall time."""
import csv
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
ORDERS={2:("v19","stock","vnni"),3:("stock","vnni","v19"),4:("vnni","v19","stock")}
MODES=("vnni","v19","stock")
IDS=[11751,13,248046,198,248045,248068]
METRICS="wall busy cpu process steal idle irq queue minflt majflt voluntary involuntary".split()


def plan():
    for series,modes in ORDERS.items():
        for m in modes:
            yield m,series,2


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def phases(mode,series,reps):
    yield from measured_phases(read(f"{mode}-{series}.csv"),mode,series,reps)


def measured_phases(rows,mode,series,reps):
    assert len({r["core"] for r in rows})==1
    assert [(int(r["run"]),int(r["pos"])) for r in rows]==[
        (i,j) for i in range(-1,reps) for j in range(2 if i<0 else 7)]
    assert all(r["mode"]==mode and int(r["count"])==(5 if int(r["pos"])==0 else 1)
               and float(r["wall"])>0 and float(r["cpu"])>0 and float(r["busy"])>0 for r in rows)
    for run in range(reps):
        trial=[r for r in rows if int(r["run"])==run]
        assert [int(r["input"]) for r in trial]==[-1,*IDS]
        assert [int(r["top"]) for r in trial]==IDS+[198]
        for stage,batch in (("prefill",trial[:1]),("decode",trial[1:])):
            n=sum(int(r["count"]) for r in batch)
            totals={k:sum(float(r[k]) for r in batch) for k in METRICS}
            assert abs(sum(totals[k] for k in ("busy","steal","irq","idle"))-totals["wall"]) < .06*len(batch)
            yield dict(mode=mode,series=series,run=run,stage=stage,tokens=n,
                       wall_tps=n/totals["wall"],active_tps=n/totals["busy"],**totals)


def records():
    checks=read("checks.csv")
    profiles=list(plan())
    assert len(checks)==sum(n for _,_,n in profiles)
    assert len({r["logits_sha256"] for r in checks if r["mode"]!="stock"})==1
    assert len({r["logits_sha256"] for r in checks if r["mode"]=="stock"})==1
    assert len({r["core"] for m,i,_ in profiles for r in read(f"{m}-{i}.csv")})==1
    for mode,series,reps in profiles:
        for record in phases(mode,series,reps):
            check,=[r for r in checks if r["mode"]==mode and int(r["series"])==series and int(r["run"])==record["run"]]
            record["probe_GBs"]=int(check["read_bytes"])/1e9/float(check["read_cpu_s"])
            yield record


def summarize(rows):
    print("mode phase n active_med active_min active_max wall_med wall_min wall_max steal_pct queue_pct major_faults")
    for mode in dict.fromkeys(r["mode"] for r in rows):
        for stage in ("prefill","decode"):
            sub=[r for r in rows if r["mode"]==mode and r["stage"]==stage]
            def values(k):
                return [r[k] for r in sub]
            stats=[]
            for key in ("active_tps","wall_tps"):
                x=values(key)
                stats.extend((median(x),min(x),max(x)))
            wall=sum(values("wall"))
            print(mode,stage,len(sub),*(f"{v:.4f}" for v in stats),
                  *(f"{100*sum(values(k))/wall:.3f}" for k in ("steal","queue")),
                  int(sum(values("majflt"))))


def export(rows,out=OUT):
    with (out/"phases.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:f"{v:.9f}" if isinstance(v,float) else v for k,v in row.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows=list(records())
    export(rows)
    summarize(rows)
