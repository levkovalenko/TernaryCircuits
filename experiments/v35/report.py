"""Recompute paired rates and verify logits of v34/v35 against v23."""
import sys
from pathlib import Path
from statistics import median
from hashlib import sha256

root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent))
from v25.report import read,write

def main(label,collect):
    modes={"radix":["split33","radix34"],"fields":["fast35","direct35"]}[label]
    order=modes+modes[::-1]+modes
    raw=read(out/f"{label}.csv")
    assert len(raw)==46 and len({r["core"] for r in raw})==1
    assert [(r["mode"],r["run"],r["pos"]) for r in raw[:4]]==[
        (mode,"-1",str(i)) for mode in modes for i in range(2)]
    ref=root.parent/"v23/out"
    checksums={r["logits_sha256"] for r in read(ref/"checks.csv") if r["mode"]=="vnni"}
    assert len(checksums)==1
    control=[r for r in read(ref/"vnni-2.csv") if r["run"]=="0"]
    if collect:
        log=(cache/f"{label}.log").read_text()
        assert log.count("TC22 calls=401 built=257 reused=144")==46
    else:
        saved=read(out/f"{label}-checks.csv")
        assert len(saved)==6
    phases=[]
    checks=[]
    for i,mode in enumerate(order):
        rows=raw[4+i*7:11+i*7]
        assert all(r["mode"]==mode and int(r["run"])==i for r in rows)
        for key in ("pos","count","input","top"):
            assert [r[key] for r in rows]==[r[key] for r in control]
        if collect:
            h=sha256()
            for j in range(7):
                data=(cache/f"{label}-{i+2}-{i}-{j}.bin").read_bytes()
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
            phases.append(dict(mode=mode,run=i,round=1+i//2,phase=phase,
                active_tps=tokens/sums["busy"],wall_tps=tokens/sums["wall"],**sums))
    if collect:
        write(out/f"{label}-checks.csv",checks)
        write(out/f"{label}-phases.csv",phases)
    else:
        assert saved==checks
        assert read(out/f"{label}-phases.csv")==[{k:str(v) for k,v in row.items()} for row in phases]
    for phase in ("prefill","decode"):
        for key in ("active_tps","wall_tps"):
            rates=[[r[key] for r in phases if r["mode"]==m and r["phase"]==phase] for m in modes]
            for m,row in zip(modes,rates):
                print(f"{phase} {key} {m} {median(row):.4f} [{min(row):.4f}, {max(row):.4f}]")
            for x,y in [(1,0)]:
                delta=[(b/a-1)*100 for a,b in zip(rates[y],rates[x])]
                print(f"{modes[x]} vs {modes[y]} paired median {median(delta):+.2f}% wins {sum(d>0 for d in delta)}/3")
    print("6 passes match v23 VNNI",checksums.pop())

if __name__=="__main__":
    main(sys.argv[1],"--collect" in sys.argv)
