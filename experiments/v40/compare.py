"""Recompute complete-trace medians, with no phase mixing across trials."""
from pathlib import Path
import csv
from statistics import median

out=Path(__file__).resolve().parent/"out"
def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def compare():
    cases=[("v38","pair","fast35"),("v38","pair","joint38"),
           ("v39","hybrid39","hybrid39"),("v39","vnni","vnni"),
           *(("v40",name,name) for name in ("auto40","compact","free","block","again"))]
    ref={r["logits_sha256"] for r in rows(out.parents[1]/"v23/out/checks.csv") if r["mode"]=="vnni"}
    assert len(ref)==1
    print("mode prefill_CPU decode_CPU prefill_wall decode_wall total_CPU_s total_wall_s major_faults")
    for version,label,mode in cases:
        folder=out.parents[1]/version/"out"
        data=[r for r in rows(folder/f"{label}-phases.csv") if r["mode"]==mode]
        checks=[r for r in rows(folder/f"{label}-checks.csv") if r["mode"]==mode]
        assert len(checks)==3 and {r["logits_sha256"] for r in checks}==ref
        assert len(data)==6
        runs={r["run"] for r in checks}
        assert len(runs)==3
        for i in runs:
            assert sorted(r["phase"] for r in data if r["run"]==i)==["decode","prefill"]
        rates=[median(float(r[k]) for r in data if r["phase"]==phase)
               for k in ("active_tps","wall_tps") for phase in ("prefill","decode")]
        totals=[median(sum(float(r[k]) for r in data if r["run"]==i) for i in runs)
                for k in ("busy","wall")]
        print(mode,*(f"{x:.4f}" for x in rates+totals),sum(int(float(r["majflt"])) for r in data))
    print("27 passes match v23 VNNI",next(iter(ref)))

if __name__=="__main__":
    compare()
