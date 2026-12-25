"""Reconcile per-call measurements, byte hashes, gold histories and greedy chains."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import sys
import numpy as np
from corpus import load, Task

TEST = ("v42","v79","v83")
ALL = ("prism", *TEST)
EOG = {248044,248046,248063,248064,248065}
OUT = Path("out")
CACHE = Path("cache")
N = 248320


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(path,"w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected(name, tasks):
    stock = name == "stock"
    legacy = name == "legacy"
    for index,key in enumerate(["legacy"] if legacy else tasks):
        for r in range(1 if stock else 2):
            if not legacy or not r:
                yield (key, "prism" if stock else "v42", "prefill", r)
            for i in range(1 if legacy else 2):
                fixed = not legacy and (i+r+index)%2
                for j in range(1 if stock else 3):
                    arm = "prism" if stock else TEST[(index+int(fixed)+(2-j if r else j))%3]
                    yield (key,arm,"reg" if legacy else ("fixed" if fixed else "free"),r)


def check_recovery():
    """Only this recorded Prism run required a separate warmup after six tasks."""
    if (OUT/"legacy_incomplete.csv").exists():
        rows=read(OUT/"legacy_incomplete.csv")[2:]
        assert len(rows)==5
        archive={int(r["pos"]):r for r in read("../v84/out/long-checks.csv")
                 if r["case"]=="legacy" and r["version"]=="v71" and r["run"]=="0"}
        for i,(r,h) in enumerate(zip(rows,read(OUT/"excluded.csv"),strict=True)):
            assert r["mode"]=="legacy_v42_prefill" and int(r["pos"])==i and r["pos"]==h["pos"]
            assert r["top"]==h["top"]==archive[i]["top"] and h["sha256"]==archive[i]["sha256"]
    if not (OUT/"part1.txt").exists():
        return
    first=read(OUT/"part1.csv")
    second=read(OUT/"part2.csv")
    assert len({r["mode"].split("_")[0] for r in first})==6
    assert {r["mode"].split("_")[0] for r in second}=={"loop","series"}
    assert [r["count"] for r in second[:2]]==["16","1"] and all(r["run"]=="-1" for r in second[:2])
    assert first+second[2:]==read(OUT/"stock.csv")
    p1,p2=[(OUT/f"part{i}.txt").read_text().splitlines() for i in [1,2]]
    assert p1[-1]==p2[0]=="START,loop_prism_prefill,0"
    assert p1[:-1]+p2==(OUT/"stock.txt").read_text().splitlines()


def data(name, tasks):
    """Check all launches even if the free response has no decode calls."""
    seq = list(expected(name,tasks))
    legacy = name=="legacy"
    lines = (OUT/f"{name}.txt").read_text().splitlines()
    start, peaks, states = [], {}, defaultdict(list)
    for i,line in enumerate(lines):
        if line.startswith(("START,", "STEP,")):
            op,tag,r = line.split(",")
            start.append((*tag.split("_"),int(r)))
            assert (op=="START") == tag.endswith("_prefill")
            if op=="START":
                h,path = lines[i+1].split()
                assert re.fullmatch("[a-f0-9]{64}",h) and path == f"cache/{name}/state"
                states[tag.split("_")[0]].append(h)
        elif line.startswith("PEAK,"):
            _,key,rss = line.split(",")
            assert key not in peaks and int(rss)>0
            peaks[key] = int(rss)
        else:
            assert lines[i-1].startswith("START,")
    assert start == seq and list(states)==list(peaks)
    for key,hashes in states.items():
        assert len(set(hashes))==1, ("Different post-prefill state", name, key, hashes)
    raw = read(OUT/f"{name}.csv")
    assert [int(r["count"]) for r in raw[:2]] == [16,1]
    assert all(r["run"]=="-1" and r["mode"].endswith("_warm") for r in raw[:2])
    series = {s:[] for s in seq}
    for r in raw[2:]:
        assert int(r["core"])==2 and all(float(r[k])>0 for k in ("wall","busy","cpu"))
        assert 0<=int(r["top"])<N and int(r["majflt"])>=0
        series[(*r["mode"].split("_"),int(r["run"]))].append(r)
    assert raw[2:]==[t for rows in series.values() for t in rows]
    for (key,arm,path,r),rows in series.items():
        if path=="prefill":
            sizes = [128]*7+[104] if legacy else [32]
            assert [int(c["count"]) for c in rows]==sizes
            assert all(int(c["input"])==-1 for c in rows)
            offset=0
        else:
            offset=8
            assert all(int(c["count"])==1 for c in rows)
            head = pre(series,key,arm,r)
            feeds = tuple(int(c["input"]) for c in rows)
            if path=="fixed":
                assert feeds==tasks[key].gold[:-1] and EOG.isdisjoint(feeds)
            else:
                ids = tuple(int(c["top"]) for c in [head,*rows])
                assert feeds==ids[:-1]
                if path=="reg":
                    assert len(rows)==16
                else:
                    limit=80 if key=="series" else 16
                    assert EOG.isdisjoint(feeds) and len(ids)<=limit
                    assert ids[-1] in EOG or len(ids)==limit
        assert [int(c["pos"]) for c in rows]==list(range(offset,offset+len(rows)))
    return series, max(peaks.values())


def pre(series,key,arm,r):
    return series[key,"prism" if arm=="prism" else "v42","prefill",0 if key=="legacy" else r][-1]


def ident(row):
    return row["mode"],int(row["run"]),int(row["pos"])


def output(name,row):
    tag,r,pos=ident(row)
    x=np.fromfile(CACHE/name/f"{tag}-{r}-{pos}.bin",dtype="<f4")
    assert x.shape==(N,) and np.isfinite(x).all() and int(np.argmax(x))==int(row["top"])
    return x


def logp(x):
    y=x.astype(np.float64)-x.max()
    return y-np.log(np.exp(y).sum())


def score(reference, actual, target):
    p,q=logp(reference),logp(actual)
    return -q[target], float((np.exp(p)*(p-q)).sum())


def collect(tasks, runs):
    needed = set()
    for task in tasks.values():
        needed.update(task.gold)
        needed.update(task.body)
    for name in runs:
        hashes=[]
        for rows in runs[name].values():
            for row in rows:
                x = output(name,row)
                needed.add(int(row["top"]))
                hashes.append(dict(mode=row["mode"],run=row["run"],pos=row["pos"],top=row["top"],
                                   sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        write(OUT/f"{name}_hashes.csv",hashes)
    files = [(CACHE/name/"pieces.tsv").read_bytes() for name in runs]
    assert all(f==files[0] for f in files)
    tokens = []
    end = set()
    for i,line in enumerate(files[0].decode().splitlines()):
        num,stop,piece = line.split("\t")
        assert int(num)==i
        if int(stop):
            end.add(i)
        if i in needed:
            tokens.append(dict(token=i,piece_hex=piece))
    assert end==EOG and i+1==N
    write(OUT/"tokens.csv",tokens)
    scores=[]
    for key,task in tasks.items():
        for arm in ALL:
            name = "stock" if arm=="prism" else "test"
            seq = fixed(runs[name],key,arm)
            ref = fixed(runs["test"],key,"v42")
            for j,(a,b,token) in enumerate(zip(ref,seq,task.gold,strict=True),start=1):
                nll,kl = score(output("test",a),output(name,b),token)
                scores.append(dict(task=key,arm=arm,index=j,target=token,top=b["top"],
                                   nll=f"{nll:.10f}",kl=f"{kl:.10f}"))
    write(OUT/"scores.csv",scores)


def fixed(series,key,arm,r=0):
    return [pre(series,key,arm,r),*series[key,arm,"fixed",r]]


def signatures(name,series):
    checked={}
    rows = [r for calls in series.values() for r in calls]
    for r,h in zip(rows,read(OUT/f"{name}_hashes.csv"),strict=True):
        assert ident(r)==ident(h) and r["top"]==h["top"]
        digest=h["sha256"]
        assert re.fullmatch("[a-f0-9]{64}",digest)
        assert ident(r) not in checked
        checked[ident(r)]=digest
    for (key,arm,path,r),calls in series.items():
        if r==1:
            ref=series[key,arm,path,0]
            assert len(ref)==len(calls)
            for x,y in zip(calls,ref,strict=True):
                assert checked[ident(x)]==checked[ident(y)] and x["top"]==y["top"]
        if path=="free":
            for x,y in zip(calls,series[key,arm,"fixed",r]):
                if x["input"]!=y["input"]:
                    break
                assert checked[ident(x)]==checked[ident(y)] and x["top"]==y["top"]
    if name=="legacy":
        archive={(h["version"],int(h["pos"])):h for h in read("../v84/out/long-checks.csv")
                 if h["case"]=="legacy" and h["run"]=="0"}
        for row in rows:
            arm=row["mode"].split("_")[1]
            if arm!="v79":
                h=archive["v71" if arm=="v42" else arm,int(row["pos"])]
                assert h["sha256"]==checked[ident(row)] and h["top"]==row["top"]
    return checked


def decode(ids, pieces):
    return b"".join(pieces[i] for i in ids).decode("utf-8",errors="replace")


def success(ids, pieces, task: Task):
    done = ids[-1] in EOG
    text = decode(ids[:-1] if done else ids, pieces)
    return text, done, done and text==task.answer


@dataclass
class Study:
    tasks: dict
    runs: dict
    rss: dict
    signatures: dict
    pieces: dict
    scores: dict


def audit(rebuild=False):
    tasks=load()
    check_recovery()
    assert (OUT/"backing.txt").read_text().strip()=="BACKING,1610612736,5999616000"
    runs,rss={},{}
    for name in ("stock","test","legacy"):
        runs[name],rss[name]=data(name,tasks)
    if rebuild:
        collect(tasks,runs)
    checks={k:v for name in runs for k,v in signatures(name,runs[name]).items()}
    assert len(checks)==sum(len(rows) for series in runs.values() for rows in series.values())
    pieces={int(row["token"]):bytes.fromhex(row["piece_hex"]) for row in read(OUT/"tokens.csv")}
    scores=defaultdict(list)
    for row in read(OUT/"scores.csv"):
        key,arm=row["task"],row["arm"]
        assert key in tasks and arm in ALL
        scores[key,arm].append(row)
    for key,task in tasks.items():
        assert decode(task.gold[:-1],pieces)==task.answer and decode(task.body,pieces)==task.text
        for arm in ALL:
            group=runs["stock" if arm=="prism" else "test"]
            seq=fixed(group,key,arm)
            for j,(row,r,target) in enumerate(zip(scores[key,arm],seq,task.gold,strict=True)):
                assert int(row["index"])==j+1 and row["top"]==r["top"] and int(row["target"])==target
                assert 0<=float(row["nll"])<math.inf and 0<=float(row["kl"])<math.inf
                ref=fixed(runs["test"],key,"v42")[j]
                if checks[ident(ref)]==checks[ident(r)]:
                    assert float(row["kl"])==0 and row["nll"]==scores[key,"v42"][j]["nll"]
                if r["top"]!=row["target"]:
                    assert float(row["nll"])>=math.log(2)-1e-9
    return Study(tasks,runs,rss,checks,pieces,scores)


if __name__=="__main__":
    study=audit(sys.argv[1:]==["--collect"])
    print("Verified",len(study.signatures),"logit fingerprints and",
          sum(map(len,study.scores.values())),"target observations")
    print("Process peaks in KiB",study.rss)
