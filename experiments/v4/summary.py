"""Paired wall times. Resample consecutive blocks of 5 pairs within each seed."""
import csv
import random
import sys
import statistics as st
from pathlib import Path

root=Path(sys.argv[1] if len(sys.argv)>1 else 'out')
seeds=(1807,3178,6202)
def read(tag,seed):
    with (root/f"{tag}-{seed}.csv").open() as f:
        return list(csv.DictReader(f))

def show(scope,batches):
    pairs=sum(batches,[])
    a,b=zip(*pairs)
    if any(len(batch)!=60 for batch in batches):
        raise ValueError("Incomplete benchmark")
    print(scope, "n",len(a),"wins",sum(x>y for x,y in pairs))
    for label,seq in [('baseline',a),('v4',b)]:
        print(label,"p10/p50/p90",*[round(v,5) for v in st.quantiles(seq,n=10,method="inclusive")[::4]])
    gen=random.Random(8001)
    blocks=[[batch[j:j+5] for j in range(0,60,5)] for batch in batches]
    def speed(values):
        x,y=zip(*values)
        return st.median(x)/st.median(y)
    def resample():
        return speed([pair for batch in blocks for chunk in gen.choices(batch,k=len(batch)) for pair in chunk])
    boot=sorted(resample() for _ in range(3000))
    print("ratio",round(speed(pairs),4),"time_saved", round(100*(1-1/speed(pairs)),2),
          "bootstrap95",round(boot[74],4),round(boot[2924],4))
    print("seeds",[tuple(round(v,4) for v in (st.median(x),st.median(y),st.median(x)/st.median(y))) for x,y in map(lambda t: list(zip(*t)),batches)])

batches=[]
for seed in seeds:
    rows=read("int",seed)
    t={(int(r['round']),r["method"]):float(r["ms"]) for r in rows}
    batches.append([(t[i,"v3"],t[i,"1_0_1_8_0"]) for i in range(60)])
show("int8",batches)
for scope in ("pair","ffn"):
    levels=[[r for r in read("graph",s) if r["scope"]==scope] for s in seeds]
    show(scope,[[(float(r["prism_ms"]),float(r["v4_ms"])) for r in rows] for rows in levels])
    rows=sum(levels,[])
    for col in ("gate_l2","up_l2","out_l2"):
        vals=[float(r[col]) for r in rows]
        print(col,"median",st.median(vals),"max",max(vals))
    if scope=="ffn":
        z=[int(r["changed_q8_bytes"]) for r in rows]
        print("changed inputs",sum(v>0 for v in z),"sum changed bytes",sum(z),"max",max(z))

if (root/"ablation.csv").exists():
    with (root/"ablation.csv").open() as f:
        ablation=list(csv.DictReader(f))
    for scope in ("shift","fusion","down"):
        records=[r for r in ablation if r["scope"]==scope]
        x=[float(r["baseline_ms"]) for r in records]
        y=[float(r["v4_ms"]) for r in records]
        print(scope,"n",len(x),"medians",round(st.median(x),5),round(st.median(y),5),"ratio",round(st.median(x)/st.median(y),4),"wins",sum(a>b for a,b in zip(x,y)),"max_l2",max(float(r["l2"]) for r in records))
