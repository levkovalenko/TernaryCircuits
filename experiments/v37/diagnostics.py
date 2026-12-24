"""Show the spread and fault counts without dropping slow runs."""
from pathlib import Path
from statistics import median
import csv

root=Path(__file__).resolve().parent
print("mode phase median_active median_wall total_steal_s total_idle_s major_faults_by_pass")
for label in ("mix37","vnni","fast35","repeat"):
    with (root/"out"/f"{label}-phases.csv").open() as f:
        rows=list(csv.DictReader(f))
    for phase in ("prefill","decode"):
        part=[r for r in rows if r["phase"]==phase]
        assert [int(r["run"]) for r in part]==[0,1,2]
        def values(key):
            return [float(r[key]) for r in part]
        print(label,phase,*(round(median(values(k)),4) for k in ("active_tps","wall_tps")),
              *(round(sum(values(k)),2) for k in ("steal","idle")),
              ",".join(str(int(x)) for x in values("majflt")))
