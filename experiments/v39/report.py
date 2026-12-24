"""One load per layout. Keep both active and observed times separate."""
import sys
from pathlib import Path
from statistics import median
from hashlib import sha256

root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent))
from v25.report import read,write

def validate(root,mode,collect,expected,weights):
    cache=root/"cache"
    out=root/"out"
    raw=read(out/f"{mode}.csv")
    assert len(raw)==23 and {r["core"] for r in raw}=={raw[0]["core"]}
    assert [(r["run"],r["pos"]) for r in raw[:2]]==[("-1","0"),("-1","1")]
    rpath=root.parent/"v23/out"
    control=[r for r in read(rpath/"vnni-2.csv") if r["run"]=="0"]
    ref={r["logits_sha256"] for r in read(rpath/"checks.csv") if r["mode"]=="vnni"}
    assert len(ref)==1
    assert len(weights)==401
    if collect and expected!='vnni':
        log=(cache/f"{mode}.log").read_text()
        assert log.count("TC39 calls=401")==23
        packed=[line.split("PACK39,")[1].split(",") for line in log.splitlines() if "PACK39," in line]
        assert sorted(packed)==sorted([list(r.values()) for r in weights])
        write(out/f"{mode}-allocation.csv",weights)
    if not collect:
        saved=read(out/f"{mode}-checks.csv")
        assert len(saved)==3
        if expected!="vnni":
            assert read(out/f"{mode}-allocation.csv")==weights
    phases=[]
    checks=[]
    for i in range(3):
        rows=raw[2+i*7:9+i*7]
        assert all(r["mode"]==expected and int(r["run"])==i for r in rows)
        for key in ("pos","count","input","top"):
            assert [r[key] for r in rows]==[r[key] for r in control]
        if collect:
            h=sha256()
            for j in range(7):
                data=(cache/f"{mode}-{i}-{j}.bin").read_bytes()
                assert len(data)==248320*4
                h.update(data)
            digest=h.hexdigest()
        else:
            digest=saved[i]["logits_sha256"]
        assert digest in ref
        checks.append(dict(mode=mode,run=str(i),logits_sha256=digest))
        for phase,tokens,part in [("prefill",5,rows[:1]),("decode",6,rows[1:])]:
            sums={k:round(sum(float(r[k]) for r in part),9)
                  for k in ("busy","wall","steal","queue","irq","idle","majflt")}
            assert sums["busy"]>0 and sums["wall"]>0
            phases.append(dict(mode=mode,run=i,phase=phase,active_tps=tokens/sums["busy"],
                               wall_tps=tokens/sums["wall"],**sums))
    if collect:
        write(out/f"{mode}-checks.csv",checks)
        write(out/f"{mode}-phases.csv",phases)
    else:
        assert saved==checks
        assert read(out/f"{mode}-phases.csv")==[{k:str(v) for k,v in row.items()} for row in phases]
    print(mode,sum(int(r["bytes"]) for r in weights),"bytes",checks[0]["logits_sha256"])
    for phase in ("prefill","decode"):
        for key in ("active_tps","wall_tps"):
            vals=[r[key] for r in phases if r["phase"]==phase]
            print(f"{phase} {key} {median(vals):.4f} [{min(vals):.4f}, {max(vals):.4f}]")
    print("major faults",*[int(r["majflt"]) for r in phases])


def standalone(name,collect):
    assert name in ("hybrid39","vnni")
    weights=[]
    for r in read(root.parent/"v17/out/matrices.csv"):
        n=int(r["rows"])*int(r["groups"])
        weights.append(dict(name=r["name"],route="4" if name=="hybrid39" else "0",
                            bytes=str(n*(28 if name=="hybrid39" else 34))))
    validate(root,name,collect,name,weights)

if __name__=="__main__":
    collect="--collect" in sys.argv
    for name in ([sys.argv[1]] if collect else ["hybrid39","vnni"]):
        standalone(name,collect)
