"""Diagnostic only. Compare two equal row slices per projection, alternating kernel order."""
from collections import defaultdict
import csv
from statistics import median
import sys
from graphs import HERE, OUT, cost

def extract():
    text = (HERE/"cache/pair.log").read_text()
    by_pass = defaultdict(dict)
    for line in text.splitlines():
        if "TCPAIR," not in line:
            continue
        call, name, half, pq, vnni = line.split("TCPAIR,")[1].split(",")
        step, col = divmod(int(call),401)
        assert name not in by_pass[step]
        by_pass[step][name] = (int(half),col,int(pq),int(vnni))
    # Discard short prefill records, then discard the single warm-up decode.
    steps = [k for k in sorted(by_pass) if len(by_pass[k])==401]
    assert len(steps)==13, [(k,len(d)) for k,d in by_pass.items()]
    steps=steps[1:]
    with (OUT/"paired.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["name","pq_half","pq_first_mask"]+
                        [f"{arm}{i}_ns" for i in range(12) for arm in ("pq","vnni")])
        for name in sorted(by_pass[steps[0]]):
            measurements=[by_pass[k][name] for k in steps]
            assert len({x[0] for x in measurements})==1
            mask=sum((1-(k*401+x[1])%2)<<i for i,(k,x) in enumerate(zip(steps,measurements)))
            writer.writerow([name,measurements[0][0],mask]+[n for x in measurements for n in x[2:]])


def report():
    with (OUT/"matrices.csv").open() as f:
        categories = {r["name"]:cost(r)[0] for r in csv.DictReader(f)}
    with (OUT/"paired.csv").open() as f:
        rows=list(csv.reader(f))[1:]
    assert len(rows)==401 and {r[0] for r in rows}==categories.keys()
    stats=defaultdict(list)
    for name, half, mask, *fields in rows:
        mask=int(mask)
        assert half in ("0","1") and mask.bit_count()==6 and len(fields)==24
        for i in range(12):
            a,b=map(int, fields[2*i:2*i+2])
            assert min(a,b)>0
            for key in ("total",categories[name],"pq_first" if mask>>i&1 else "vnni_first",
                        "pq_half_"+half):
                stats[key].append((i,a,b))
    for key in sorted(stats):
        records=stats[key]
        a=sum(r[1] for r in records)
        b=sum(r[2] for r in records)
        print(f"{key} n={len(records)} VNNI_wins={sum(x>y for _,x,y in records)} "
              f"PQ_ms={a/1e6:.2f} VNNI_ms={b/1e6:.2f} ratio={a/b:.4f}")
    ratios=[]
    for i in range(12):
        subset=[r for r in stats["total"] if r[0]==i]
        assert len(subset)==401
        ratios.append(sum(x for _,x,y in subset)/sum(y for _,x,y in subset))
    print("per_step", " ".join(f"{r:.4f}" for r in ratios))
    print(f"median={median(ratios):.4f}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if "--extract" in sys.argv:
        extract()
    report()
