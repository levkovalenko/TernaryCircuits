"""One 50:50 split per matrix and alternating kernel order by invocation."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
from statistics import median

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
COLUMNS=["name","bit_half","bit_first_mask"]+[f"{arm}{step}_ns" for step in range(12) for arm in ("bit","vnni")]


def extract():
    passes=defaultdict(dict)
    for line in (HERE/"cache/bitpair.log").read_text().splitlines():
        if "TCBITPAIR," not in line:
            continue
        call,name,half,bit,vnni=line.split("TCBITPAIR,")[1].split(",")
        step=int(call)//401
        assert name not in passes[step]
        passes[step][name]=(int(half),int(call)%2==0,int(bit),int(vnni))
    # Prompt prefill computes one column for only the final FFN and head.
    # Require the exact 3 prefill, 1 warm-up and 12 measured call pattern.
    assert sorted(passes)==list(range(16))
    assert all(len(passes[k])==(4 if k in (0,2,9) else 401) for k in passes)
    steps=[*range(3,9),*range(10,16)]
    with (OUT/"paired.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(COLUMNS)
        for name in sorted(passes[steps[0]]):
            results=[passes[k][name] for k in steps]
            assert len({r[0] for r in results})==1
            mask=sum(int(r[1])<<i for i,r in enumerate(results))
            writer.writerow([name,results[0][0],mask,*[x for r in results for x in r[2:]]])


def report():
    with (HERE.parent/"v17/out/matrices.csv").open() as f:
        names={r["name"] for r in csv.DictReader(f)}
    with (OUT/"paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(names)==401 and {r["name"] for r in rows}==names
    groups=defaultdict(list)
    for r in rows:
        mask=int(r["bit_first_mask"])
        assert mask.bit_count()==6 and mask<4096 and r["bit_half"] in {"0","1"}
        for step in range(12):
            times=int(r[f"bit{step}_ns"]),int(r[f"vnni{step}_ns"])
            assert min(times)>0
            for key in ["all","bit_first" if mask>>step&1 else "vnni_first",
                        "bit_half_"+r["bit_half"],r["name"].split(".")[-2],step]:
                groups[key].append(times)
    def ratio(pairs):
        return sum(a for a,b in pairs)/sum(b for a,b in pairs)
    print("group n vnni_wins bit_ms vnni_ms bit_time_over_vnni")
    for key in sorted(k for k in groups if isinstance(k,str)):
        tests=groups[key]
        print(key,len(tests),sum(a>b for a,b in tests),f"{sum(a for a,b in tests)/1e6:.3f}",
              f"{sum(b for a,b in tests)/1e6:.3f}",f"{ratio(tests):.4f}")
    ratios=[ratio(groups[i]) for i in range(12)]
    print("per_step",*(f"{r:.4f}" for r in ratios))
    print(f"median={median(ratios):.4f}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if "--extract" in sys.argv:
        extract()
    else:
        report()
