"""Regenerate summaries only from the published logs, plus binary checks at collection."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import math
import re
from pathlib import Path
from statistics import median

import numpy as np
from account import COUNTS, OUT, PLANS, read, write

ROOT=OUT.parent.parent
ORDER=("ref1","pack1","pack2","ref2")
PHASES=("prefill","generation")


def table(filename,records,collect):
    path=OUT/filename
    if collect:
        write(path,records)
    assert read(path)==[{k:str(v) for k,v in row.items()} for row in records],filename


def read_flow():
    samples=defaultdict(dict)
    with (OUT/"probe.flow").open() as f:
        for record in csv.reader(f):
            assert record[0]=="FLOW" and record[1] in ("check","time")
            if record[1]=="check":
                assert len(record)==5 and record[-1]=="3"
                continue
            _,_,layer,n,r,slot,mode,wall,cpu=record
            l,n,r,s=map(int,(layer,n,r,slot))
            assert l in (0,17,47) and n in COUNTS and 0<=r<8 and 0<=s<4
            assert mode==PLANS[(r+(s if r<4 else 3-s))%4]
            for clock,t in (("wall",wall),("thread",cpu)):
                group=samples[n,l,clock,r]
                assert mode not in group and int(t)>0
                group[mode]=int(t)
    assert len(samples)==3*3*2*8 and all(set(g)==set(PLANS) for g in samples.values())
    return samples


def unit(collect):
    samples=read_flow()
    summary=[]
    for n in COUNTS:
        for clock in ("wall","thread"):
            for layer in (0,17,47,"all"):
                subset=[d for (size,l,t,_),d in samples.items()
                        if n==size and t==clock and layer in (l,"all")]
                for m in PLANS:
                    ms=[d[m]/1e6 for d in subset]
                    ratios=[d[m]/d["full"] for d in subset]
                    summary.append(dict(n=n,clock=clock,layer=layer,plan=m,count=len(ms),
                        median_ms=f"{median(ms):.6f}",min_ms=f"{min(ms):.6f}",max_ms=f"{max(ms):.6f}",
                        median_relative_time=f"{median(ratios):.8f}",wins=sum(t<1 for t in ratios)))
    table("unit.csv",summary,collect)


def raw(name):
    data=read(OUT/(name+".csv"))
    assert {r["core"] for r in data}=={"2"}
    assert [(r["mode"],r["run"],r["count"]) for r in data[:2]]==[("warm","-1","16"),("warm","-1","1")]
    mode="leader" if name.startswith("ref") else "probe" if name=="probe" else "pack"
    rec=data[2:]
    assert all(r["mode"]==mode and r["run"]=="0" for r in rec)
    if mode=="probe":
        assert (OUT/"probe.plan").read_text().strip()=="0 test sample 232 0 probe 1"
        assert [int(r["pos"]) for r in rec]==[0,1,8]
        assert [int(r["count"]) for r in rec]==[128,104,1]
        assert rec[2]["input"]==rec[1]["top"]
        ids=(OUT/"sample.ids").read_text().split()
        assert len(ids)==232
        for key in ("legacy","code"):
            other=(ROOT/f"v84/out/{key}.ids").read_text().split()
            # No shared contiguous sequence of eight IDs with either regression case.
            def windows(seq):
                return {tuple(seq[i:i+8]) for i in range(len(seq)-7)}
            assert windows(ids).isdisjoint(windows(other))
    else:
        assert (OUT/f"{name}.plan").read_text().strip()==f"0 cal legacy 1000 0 {mode} 1"
        assert [int(r["pos"]) for r in rec]==list(range(24))
        assert [int(r["count"]) for r in rec]==[128]*7+[104]+[1]*16
        assert all(rec[j]["input"]==rec[j-1]["top"] for j in range(8,24))
        if mode=="pack":
            events=(OUT/f"{name}.flow").read_text().splitlines()
            # Each prefill has 63 full-width FFNs and one final one-token FFN.
            assert events==["FLOW,batch,pack,1"]*24
    return rec


def analyze(collect):
    assert (ROOT/"v84/out/legacy.ids").read_bytes()==(ROOT/"v58/out/prompt.ids").read_bytes()
    if collect:
        assert (OUT/"legacy.ids").read_bytes()==(ROOT/"v84/out/legacy.ids").read_bytes()
    reference=[r for r in read(ROOT/"scheduler/out/checks.csv") if r["build"]=="leader"]
    assert len(reference)==24
    saved=[] if collect else read(OUT/"checks.csv")
    checks,phases=[],[]
    for name in ("probe",*ORDER):
        data=raw(name)
        for r in data:
            pos=int(r["pos"])
            if collect:
                buf=Path(f"cache/{name}-0-{pos}.bin").read_bytes()
                logits=np.frombuffer(buf,dtype="<f4")
                assert len(logits)==248320 and np.isfinite(logits).all() and logits.argmax()==int(r["top"])
                digest=sha256(buf).hexdigest()
            else:
                digest=saved[len(checks)]["sha256"]
                assert len(bytes.fromhex(digest))==32
            if name!="probe":
                assert reference[pos]["pos"]==str(pos) and reference[pos]["top"]==r["top"]
                assert reference[pos]["sha256"]==digest,(name,pos)
            checks.append(dict(name=name,pos=pos,top=r["top"],sha256=digest))
        if name=="probe":
            continue
        rss=int((OUT/f"{name}.rss_kib").read_text())
        assert rss>0
        for phase,part in zip(PHASES,(data[:8],data[8:]),strict=True):
            tokens=sum(int(r["count"]) for r in part)
            times={k:sum(float(r[k]) for r in part) for k in ("busy","wall","steal","majflt")}
            assert all(math.isfinite(x) and x>=0 for x in times.values())
            phases.append(dict(name=name,phase=phase,tokens=tokens,rss_kib=rss,
                               **{k:f"{v:.9f}" for k,v in times.items()},
                               busy_tps=f"{tokens/times['busy']:.8f}",wall_tps=f"{tokens/times['wall']:.8f}"))
    if collect:
        buffers=[]
        for name in ORDER:
            log=Path(f"cache/{name}.log").read_text()
            size,=re.findall(r"sched_reserve: +CPU compute buffer size = +([0-9.]+) MiB",log)
            assert "DONE,0" in log
            buffers.append(dict(name=name,compute_buffer_mib=size))
        write(OUT/"reserve.csv",buffers)
    reserves=read(OUT/"reserve.csv")
    assert [r["name"] for r in reserves]==list(ORDER)
    assert all(float(r["compute_buffer_mib"])>0 for r in reserves)
    table("checks.csv",checks,collect)
    table("phases.csv",phases,collect)
    print("Verified",len(checks)-3,"regression hashes and 3 probe records")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    cli.add_argument("--unit-only",action="store_true")
    args=cli.parse_args()
    unit(args.collect)
    raw("probe")
    if not args.unit_only:
        analyze(args.collect)
