import sys
from pathlib import Path
from statistics import median
import csv

name=sys.argv[1] if len(sys.argv)>1 else "matrix"
assert name in ("matrix","long")
data=list(csv.DictReader((Path(__file__).parent/f"out/{name}.csv").open()))
assert len(data)==64 and len({r["checksum"] for r in data})==1
assert {r["repeats"] for r in data}==({"192"} if name=="long" else {"24"})
for key in ["busy_s","wall_s"]:
    print(key,"ms per matrix, median [min, max]")
    times={}
    for mode in ("vnni17","split33","radix34","wide34","natural323","old35","fast35","direct35"):
        rows=[r for r in data if r["name"]==mode]
        assert [int(r["round"]) for r in rows]==list(range(8))
        assert sorted(int(r["position"]) for r in rows)==list(range(8))
        ms=[float(r[key])*1e3/int(r["repeats"]) for r in rows]
        times[mode]=ms
        print(f"{mode:11} {median(ms):.3f} [{min(ms):.3f}, {max(ms):.3f}]")
    for new,base in [("fast35","split33"),("radix34","split33"),("old35","natural323"),
                     ("fast35","old35"),("fast35","vnni17"),("fast35","direct35")]:
        ratios=[a/b for a,b in zip(times[base],times[new])]
        print(f"{new} vs {base}: {median(ratios):.3f}x {sum(x>1 for x in ratios)}/8 wins")
