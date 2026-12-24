import csv
from pathlib import Path
from statistics import median

data=list(csv.DictReader((Path(__file__).parent/"out/micro.csv").open()))
assert len(data)==32 and len({r["checksum"] for r in data})==1
for key in ["busy_s","wall_s"]:
    print(key,"microseconds, median [min, max], paired speedup vs V31")
    for mode in ("lut31","recycle32","stream32","arith8"):
        rows=[r for r in data if r["name"]==mode]
        assert [int(r["round"]) for r in rows]==list(range(8))
        assert sorted(int(r["position"]) for r in rows)==sorted(list(range(4))*2)
        us=[float(r[key])*1e6/int(r["tables"]) for r in rows]
        if mode=="lut31":
            control=us
        paired=[a/b for a,b in zip(control,us)]
        print(f"{mode:10} {median(us):.3f} [{min(us):.3f}, {max(us):.3f}] {median(paired):.3f}x")
