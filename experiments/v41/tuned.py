from pathlib import Path
from statistics import median
import sys,hashlib
root=Path(__file__).resolve().parent
base=root
if "--seven" in sys.argv: root=base.parent/"v42"
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent))
from v25.report import read,write
data=read(out/"tune.csv")
ref={int(r["pos"]):r["sha256"] for r in read(base/"out/checks.csv") if r["prefix"]=="16"}
assert len(data)==20 and len(ref)==2 and len({r["core"] for r in data})==1
collect="--collect" in sys.argv
saved=[] if collect else read(out/"tune-checks.csv")
checks=[]
if collect:
    log=(cache/"tune.log").read_text()
    assert log.count("TC39 calls=401")==20
    routes=[line.split("PACK39,")[1].split(",")[1] for line in log.splitlines() if "PACK39," in line]
    assert routes==["5" if "--seven" in sys.argv else "4"]*401
for i in range(9):
    for j in range(2):
        r=data[2+2*i+j]
        assert (r["mode"],int(r["pos"]),int(r["run"]),int(r["count"]))==(["5","8","16"][(i+i//3)%3],j,i,1 if j else 16)
        digest=hashlib.sha256((cache/f"tune-{i}-{j}.bin").read_bytes()).hexdigest() if collect else saved[2*i+j]["sha256"]
        assert digest==ref[j]
        checks.append(dict(block=r["mode"],run=str(i),pos=str(j),sha256=digest))
if collect: write(out/"tune-checks.csv",checks)
else: assert saved==checks
print("block prefill_CPU decode_CPU prefill_wall decode_wall faults")
for b in ("5","8","16"):
    group=[r for r in data[2:] if r["mode"]==b]
    print(b,*(round(median(int(r['count'])/float(r[k]) for r in group if r["pos"]==p),4)
          for k in ("busy","wall") for p in ("0","1")),sum(int(r["majflt"]) for r in group))
    if b=="5": continue
    for k in ("busy","wall"):
        a=[float(r[k]) for r in data[2:] if r["pos"]=="0" and r["mode"]=="5"]
        c=[float(r[k]) for r in group if r["pos"]=="0"]
        delta=[100*(v/w-1) for v,w in zip(a,c)]
        print(b,k,"vs 5 paired",round(median(delta),3),"% wins",sum(x>0 for x in delta),"/3")
