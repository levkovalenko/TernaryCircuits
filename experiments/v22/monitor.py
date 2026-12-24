"""Sample Linux CPU counters on another vCPU; steps finish at flushed CSV rows."""
import os
import csv
import time
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
cpu=int(os.getenv("CPU","2"))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0)-{cpu})})
modes=sys.argv[1:]
cutoff=0
if not modes:
    from report import selected
    cutoff=time.time_ns()
    modes=[*("repeat-"+m for m in selected()),"circuit"]
def counters():
    with open("/proc/stat") as f:
        line=next(row for row in f if row.startswith(f"cpu{cpu} "))
    return [int(s) for s in line.split()[1:9]]

with (here/"out/cpu.csv").open("w") as out:
    log=csv.writer(out,lineterminator="\n")
    log.writerow("label,pos,wall_s,hz,user,nice,system,idle,iowait,irq,softirq,steal".split(","))
    for mode in modes:
        p=here/f"out/{mode}.csv"
        last=-1
        while True:
            if p.exists() and p.stat().st_mtime_ns>cutoff:
                with p.open() as f:
                    rows=[r for r in csv.DictReader(f) if r["run"]=="0"]
                if rows:
                    pos=int(rows[-1]["pos"])
                    if pos!=last:
                        now=time.monotonic()
                        counts=counters()
                        if last>=0 and last+1==pos:
                            log.writerow([mode,pos,round(now-start,6),os.sysconf("SC_CLK_TCK"),
                                          *[x-y for x,y in zip(counts,prev)]])
                            out.flush()
                        last=pos
                        start=now
                        prev=counts
                    if pos==6:
                        break
            time.sleep(.025)
