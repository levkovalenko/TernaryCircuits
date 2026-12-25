"""Audit graph edges and long teacher-forced decode without mixing the two passes."""
from collections import Counter
from contextlib import chdir
import csv
from hashlib import sha256
import lzma
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,"../node_profile")
sys.path.insert(0,"../answers")
from corpus import load
from nodes import events, budget

OUT=Path("out")
with chdir("../answers"):
    TASKS=load()
KEYS=list(TASKS)
COLLECT=sys.argv[1:]==["--collect"]


def read(path):
    with open(path,newline="") as stream:
        return list(csv.DictReader(stream))


def saved(name,records):
    path=OUT/name
    if COLLECT:
        with path.open("w",newline="") as f:
            writer=csv.DictWriter(f, fieldnames=records[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    assert read(path)==[{k:str(v) for k,v in row.items()} for row in records],name


def verify_calls():
    calls=read(OUT/"calls.csv")
    assert len(calls)==62 and [r["run"] for r in calls[:2]]==["-1","-1"]
    ref={(r["mode"],int(r["pos"])):r for r in read("../answers/out/test_hashes.csv") if r["run"]=="0"}
    fingerprints=[]
    for i,rec in enumerate(calls[2:]):
        if i<16:
            run=i//2
            key=KEYS[run]
            pos=8 if i%2 else 0
        else:
            run=8
            key="series"
            pos=0 if i==16 else i-9
        assert rec["core"]=="2" and (int(rec["run"]),int(rec["pos"]))==(run,pos)
        assert int(rec["input"])==(-1 if not pos else TASKS[key].gold[pos-8])
        assert int(rec["count"])==(1 if pos else 32)
        mode=key+"_v42_"+("prefill" if not pos else "fixed")
        h=ref[mode,pos]
        assert h["top"]==rec["top"]
        if COLLECT:
            x=Path(f"cache/probe-{run}-{pos}.bin").read_bytes()
            assert len(x)==248320*4 and sha256(x).hexdigest()==h["sha256"]
        fingerprints.append(dict(run=run,task=key,pos=pos,top=rec["top"],sha256=h["sha256"]))
    saved("checks.csv",fingerprints)
    return calls[18:]


def verify_edges():
    rows=read(OUT/"edges.csv")
    seen=set()
    counts={}
    for row in rows:
        run,pos,layer,n,size=(int(row[k]) for k in ("run","pos","layer","rows","bytes"))
        assert run in range(8) and pos in (0,8) and layer in range(64)
        family=row["family"]
        if family=="ffn":
            assert (row["origin"],row["consumer"])==("ffn_gate","ffn_up")
        elif layer%4==3:
            assert family=="attention" and row["origin"]=="attn_q" and row["consumer"] in ("attn_k","attn_v")
        else:
            assert (family,row["origin"],row["consumer"])==("linear","attn_qkv","attn_gate")
        edge=(run,pos,layer,row["consumer"])
        assert edge not in seen
        seen.add(edge)
        assert n==(1 if pos or (layer==63 and family=="ffn") else 32) and size==5440*n
        cnt=counts.setdefault(("decode" if pos else "prefill",family),Counter())
        cnt.update(pairs=1,rows=n,q8_bytes=size)
        for k in ("same_node","same_fp32","same_q8"):
            assert row[k] in ("0","1")
            cnt[k]+=int(row[k])
    assert len(seen)==8*2*144
    results=[dict(phase=phase,family=family,**dict(cnt)) for (phase,family),cnt in sorted(counts.items())]
    saved("overview.csv",results)
    for row in results:
        print(*row.values())


def clocks():
    for src,arm in [("stock","prism"),("test","v42")]:
        raw=read(f"../answers/out/{src}.csv")
        for r in range(1 if arm=="prism" else 2):
            subset=[t for t in raw if t["mode"]==f"series_{arm}_fixed" and int(t["run"])==r]
            assert [int(t["input"]) for t in subset]==list(TASKS["series"].gold[:-1])
            yield arm,r,subset


def profile(records):
    with lzma.open(OUT/"nodes.tsv.xz","rt") as stream:
        times=list(events(stream,records))
    assert len(times)==44
    saved("nodes.csv",[dict(pos=p,wall_ns=wall,events=num,fused=extra,**dict(sorted(t.items())))
                       for _,p,wall,num,extra,t in times])
    fields=[]
    for key,subset in [("prompt",times[:1]),("all",times[1:]),("first8",times[1:9]),("last8",times[-8:])]:
        total=sum((x[-1] for x in subset),Counter())
        elapsed=sum(x[2] for x in subset)
        assert sum(total.values())==elapsed
        for group,ns in total.most_common():
            share,twice,ideal=budget(ns,elapsed)
            fields.append(dict(window=key,group=group,calls=len(subset),time_ns=ns,share_pct=f"{share:.6f}",
                               twice=f"{twice:.6f}",ideal=f"{ideal:.6f}",saved_ms_per_call_2x=f"{ns/2e6/len(subset):.6f}"))
    saved("budget.csv",fields)
    rows=[]
    for name,r,seq in [*clocks(),("trace",0,records[1:])]:
        for clock in ("busy","wall"):
            dt=[float(c[clock]) for c in seq]
            rows.append(dict(arm=name,rep=r,clock=clock,first8_ms=f"{1000*median(dt[:8]):.3f}",
                             last8_ms=f"{1000*median(dt[-8:]):.3f}",s=f"{sum(dt):.6f}",
                             speed=f"{43/sum(dt):.6f}",majflt=sum(int(c["majflt"]) for c in seq)))
    saved("growth.csv",rows)
    print("Verified",sum(row[3] for row in times),"node groups and",401*len(times),"projections")


if __name__=="__main__":
    verify_edges()
    profile(verify_calls())
