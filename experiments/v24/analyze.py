"""Recompute the table-kernel study with the timing rules from v23."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from contextlib import redirect_stdout

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
sys.path.insert(0,str(HERE.parent/"v23"))
import report
from collect import collect
from extremes import extremes
from diagnostics import diagnostic

MODES=("v20","v20c","v21","v21c")
ORDERS={
    1:("v20","v21","v20c","v21c"),
    2:("v21c","v20c","v21","v20"),
    3:("v21","v21c","v20","v20c"),
}


def plan():
    for series,modes in ORDERS.items():
        assert sorted(modes)==sorted(MODES)
        for mode in modes:
            yield mode,series,2


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def samples(mode,series,reps):
    raw=read(f"{mode}-{series}.csv")
    yield from report.measured_phases(raw,mode,series,reps)


def records():
    checks=read("checks.csv")
    assert len(checks)==24
    hashes={r["logits_sha256"] for r in checks}
    assert len(hashes)==1
    ref={r["logits_sha256"] for r in report.read("checks.csv") if r["mode"]=="vnni"}
    print(f"sha256_matches_v23_vnni={hashes==ref}")
    assert len({r["core"] for mode,i,_ in plan() for r in read(f"{mode}-{i}.csv")})==1
    for mode,series,reps in plan():
        for record in samples(mode,series,reps):
            check,=[r for r in checks if (r["mode"],int(r["series"]),int(r["run"]))==
                                      (mode,series,record["run"])]
            record["probe_GBs"]=int(check["read_bytes"])/1e9/float(check["read_cpu_s"])
            yield record


def results(rows,mode,stage):
    subset=[r for r in rows if r["mode"]==mode and r["stage"]==stage]
    assert len(subset)==6
    return tuple(median(r[k] for r in subset) for k in ("active_tps","wall_tps"))


def compare(rows):
    baseline=list(report.records())
    print("study mode prefill_active decode_active prefill_wall decode_wall")
    for group,study,modes in [(baseline,"v23",report.MODES),(rows,"v24",MODES)]:
        for mode in modes:
            pa,pw=results(group,mode,"prefill")
            da,dw=results(group,mode,"decode")
            print(study,mode,*(f"{x:.5f}" for x in (pa,da,pw,dw)))
    print("ratio phase active wall")
    for left,right in [("v21","v20"),("v21c","v20c"),("v20c","v20"),("v21c","v21")]:
        for phase in ("prefill","decode"):
            a,b=results(rows,left,phase)
            c,d=results(rows,right,phase)
            print(f"{left}/{right}",phase,f"{a/c:.4f}",f"{b/d:.4f}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true",help="verify fresh logs and raw logits")
    parser.add_argument("--progress",action="store_true",help="show only completed processes")
    args=parser.parse_args()
    if args.progress:
        rows=[]
        for m,i,n in plan():
            if (OUT/f"{m}-{i}.csv").exists() and len(read(f"{m}-{i}.csv"))==16:
                rows.extend(samples(m,i,n))
        report.summarize(rows)
        return
    if args.collect:
        collect(plan(),HERE,OUT)
    rows=list(records())
    report.export(rows,OUT)
    for name,fn in [("summary",report.summarize),("comparison",compare),
                    ("extremes",lambda rs:extremes(rs,MODES)),
                    ("diagnostics",lambda rs:diagnostic(rs,MODES))]:
        dest=OUT/f"{name}.txt"
        with dest.open("w") as f,redirect_stdout(f):
            fn(rows)
        if name in ("summary","comparison"):
            print(dest.read_text(),end="")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
