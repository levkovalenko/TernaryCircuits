"""Rebuild exclusive wall budgets and check full-vector identities offline."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import groupby
import lzma
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "node_profile"))
from nodes import events, budget
from calls import read, write
from scopes import FUNCTIONS

OUT = HERE / "out"
BUILDS = ("stock_trace", "leader", "leader_trace")


def check_file(name, rows, collect):
    if collect:
        write(OUT / name, rows)
    assert read(OUT / name) == [{k: str(v) for k,v in row.items()} for row in rows], name


def intervals(group, wall):
    # Outer scheduler intervals include backend dispatch. Merge nested API calls.
    assert group[0][0] == group[-1][0] == 0
    start, stop = group[0][1], group[-1][1]
    assert abs(stop - start - wall) <= 2
    stack, dispatch = [], []
    total = 0
    prev = start
    for key, t in group[1:-1]:
        assert 0 < abs(key) <= len(FUNCTIONS) and prev <= t <= stop
        prev = t
        if key > 0:
            assert (key != 1 or stack) and (not stack or stack[-1][0] != 1)
            stack.append((key,t))
        else:
            entered, t0 = stack.pop()
            assert key == -entered
            if entered == 1:
                dispatch.append((t0,t))
            if not stack:
                total += t - t0
    assert not stack and dispatch and total <= wall
    return total, dispatch


def exclusive(ns, wall, group, spans):
    total, dispatch = intervals(group, wall)
    duration = sum(t1-t0 for t0,t1 in dispatch)
    j = 0
    for a,b in spans:
        while j < len(dispatch) and a >= dispatch[j][1]:
            j += 1
        assert j < len(dispatch) and dispatch[j][0] <= a <= b <= dispatch[j][1]
    before = ns.pop("outside")
    nodes = sum(ns.values())
    ns["scheduler"] = total - duration
    ns["backend_gap"] = duration - nodes
    ns["outside"] = wall - total
    assert min(ns.values()) >= 0 and sum(ns.values()) == wall
    assert ns["scheduler"] + ns["backend_gap"] + ns["outside"] == before
    return len(dispatch)


def analyze(name, data):
    groups = {}
    with (OUT / f"{name}.scopes").open() as f:
        for run,pos,k,ts in csv.reader(f, delimiter="\t"):
            assert run == "0"
            groups.setdefault(int(pos), []).append((int(k),int(ts)))
    assert list(groups) == list(range(24))
    raw = lzma.decompress((OUT / f"{name}.tsv.xz").read_bytes()).decode().splitlines()
    spans = {}
    for row in csv.reader(raw, delimiter="\t"):
        spans.setdefault(int(row[1]), []).append((int(row[7]),int(row[8])))
    entries, costs = [], []
    for run,pos,wall,count,fused,ns in events(raw,data):
        n = exclusive(ns,wall,groups[pos],spans[pos])
        entries.append(dict(build=name,pos=pos,wall_ns=wall,nodes=count,fused_extra=fused,
                            dispatches=n,**dict(sorted(ns.items()))))
        costs.append(ns)
    return entries, costs


def summarize(name, costs):
    for window, subset in [("prefill",costs[:8]), ("generation",costs[8:]),
                           ("first_4",costs[8:12]), ("last_4",costs[-4:])]:
        total = sum(subset, Counter())
        wall = sum(total.values())
        for component, t in total.most_common():
            share, twice, ideal = budget(t,wall)
            yield dict(build=name,phase=window,component=component,wall_ns=t,pct=f"{share:.6f}",
                       speedup_2x=f"{twice:.7f}",limit=f"{ideal:.7f}",
                       saved_ms_per_call_2x=f"{t/2e6/len(subset):.6f}")


def verify(collect):
    assert (HERE.parent/"v84/out/legacy.ids").read_text().split() == (HERE.parent/"v58/out/prompt.ids").read_text().split()
    if collect:
        assert (OUT/"legacy.ids").read_bytes() == (HERE.parent/"v84/out/legacy.ids").read_bytes()
    stock = [r for r in read(HERE.parent/"v58/out/checks.csv") if r["version"]=="stock" and r["run"]=="0"]
    leader = [r for r in read(HERE.parent/"node_profile/out/checks.csv") if r["build"]=="leader" and r["case"]=="legacy"]
    phases, entries, profile, checks = [], [], [], []
    for name in BUILDS:
        mode = name.split("_")[0]
        assert (OUT/f"{name}.plan").read_text().strip() == f"0 cal legacy 1000 0 {mode} 1"
        all_rows = read(OUT/f"{name}.csv")
        assert {r["core"] for r in all_rows} == {"2"}
        assert [(r["run"],r["count"]) for r in all_rows[:2]] == [("-1","16"),("-1","1")]
        data = all_rows[2:]
        expected = stock if mode=="stock" else leader
        assert len(data)==len(expected)==24
        assert [int(r["count"]) for r in data] == [128]*7 + [104]+[1]*16
        for pos,(r,ref) in enumerate(zip(data,expected,strict=True)):
            assert r["run"]=="0" and r["mode"]==mode and int(r["pos"])==pos==int(ref["pos"])
            assert r["top"] == ref["top"]
            if pos>=8:
                assert r["input"] == data[pos-1]["top"]
            if collect:
                buf = (HERE / f"cache/{name}-0-{pos}.bin").read_bytes()
                values = np.frombuffer(buf,dtype="<f4")
                assert len(values)==248320 and np.isfinite(values).all() and values.argmax()==int(r["top"])
                assert sha256(buf).hexdigest()==ref["sha256"], (name,pos,sha256(buf).hexdigest())
            checks.append(dict(build=name,pos=pos,top=r["top"],sha256=ref["sha256"]))
        rss = int((OUT/f"{name}.rss_kib").read_text())
        assert rss > 0
        for phase,part in (("prefill",data[:8]),("generation",data[8:])):
            tokens = sum(int(r["count"]) for r in part)
            times = {key:sum(float(r[key]) for r in part) for key in ("busy","wall","steal","majflt")}
            phases.append(dict(build=name,phase=phase,tokens=tokens,rss_kib=rss,
                               **{k:f"{v:.9f}" for k,v in times.items()},
                               busy_tps=f"{tokens/times['busy']:.7f}",wall_tps=f"{tokens/times['wall']:.7f}"))
        if name.endswith("_trace"):
            calls, costs = analyze(name,data)
            entries += calls
            profile += list(summarize(name,costs))
    # A missing class on any position has zero duration.
    keys = list(dict.fromkeys(k for row in entries for k in row))
    check_file("checks.csv",checks,collect)
    check_file("phases.csv",phases,collect)
    check_file("nodes.csv",[{k:row.get(k,0) for k in keys} for row in entries],collect)
    check_file("budget.csv",profile,collect)
    print("Verified",len(checks),"logit hashes,",sum(r["nodes"] for r in entries),"nodes,",len(entries),"traced calls")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    verify(cli.parse_args().collect)
