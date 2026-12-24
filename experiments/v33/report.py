"""Recompute paired rates and verify logits of v32/v33 against v23."""
import sys
from pathlib import Path
from statistics import median
from hashlib import sha256

root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent/"v25"))
from report import read,write

def main(collect):
    modes=["arith8","stream32","split33"]
    order=modes+modes[1:]+modes[:1]+modes[2:]+modes[:2]
    raw=read(out/"a.csv")
    assert len(raw)==69 and len({r["core"] for r in raw})==1
    assert [(r["mode"],r["run"],r["pos"]) for r in raw[:6]]==[
        (mode,"-1",str(i)) for mode in modes for i in range(2)]
    ref=root.parent/"v23/out"
    checksums={r["logits_sha256"] for r in read(ref/"checks.csv") if r["mode"]=="vnni"}
    assert len(checksums)==1
    control=[r for r in read(ref/"vnni-2.csv") if r["run"]=="0"]
    if collect:
        log=(cache/"a.log").read_text()
        assert log.count("TC22 calls=401 built=257 reused=144")==69
    else:
        saved=read(out/"checks.csv")
        assert len(saved)==9
    phases=[]
    checks=[]
    for i,mode in enumerate(order):
        rows=raw[6+i*7:13+i*7]
        assert all(r["mode"]==mode and int(r["run"])==i for r in rows)
        for key in ("pos","count","input","top"):
            assert [r[key] for r in rows]==[r[key] for r in control]
        if collect:
            h=sha256()
            for j in range(7):
                data=(cache/f"a-{i+3}-{i}-{j}.bin").read_bytes()
                assert len(data)==248320*4
                h.update(data)
            digest=h.hexdigest()
        else:
            digest=saved[i]["logits_sha256"]
        assert digest in checksums
        checks.append(dict(mode=mode,run=str(i),logits_sha256=digest))
        for phase,tokens,part in [("prefill",5,rows[:1]),("decode",6,rows[1:])]:
            sums={k:round(sum(float(r[k]) for r in part),9)
                  for k in ("busy","wall","steal","queue","irq","idle","majflt")}
            assert sums["busy"]>0 and sums["wall"]>0
            phases.append(dict(mode=mode,run=i,round=1+i//3,phase=phase,
                active_tps=tokens/sums["busy"],wall_tps=tokens/sums["wall"],**sums))
    if collect:
        write(out/"checks.csv",checks)
        write(out/"phases.csv",phases)
    else:
        assert saved==checks
        assert read(out/"phases.csv")==[{k:str(v) for k,v in row.items()} for row in phases]
    for phase in ("prefill","decode"):
        for key in ("active_tps","wall_tps"):
            rates=[[r[key] for r in phases if r["mode"]==m and r["phase"]==phase] for m in modes]
            for m,row in zip(modes,rates):
                print(f"{phase} {key} {m} {median(row):.4f} [{min(row):.4f}, {max(row):.4f}]")
            for x,y in [(1,0),(2,0),(2,1)]:
                delta=[(b/a-1)*100 for a,b in zip(rates[y],rates[x])]
                print(f"{modes[x]} vs {modes[y]} paired median {median(delta):+.2f}% wins {sum(d>0 for d in delta)}/3")
    print("9 passes match v23 VNNI",checksums.pop())

if __name__=="__main__":
    main("--collect" in sys.argv)
