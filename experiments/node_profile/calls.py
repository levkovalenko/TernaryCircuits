"""Audit synchronized full-network calls and compute phase durations from the same clock."""
from hashlib import sha256
from pathlib import Path
import sys
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE.parent))
from v25.report import read, write

BUILDS = ("leader", "leader_trace", "stock", "stock_trace")


def check_file(name, rows, collect):
    target = OUT / name
    if collect:
        write(target, rows)
    assert read(target) == [{k: str(v) for k,v in row.items()} for row in rows], name


def cases(build):
    return ["code", "legacy"] if build.startswith("leader") else ["code"]


def calls(build):
    records = read(OUT / f"{build}.csv")
    assert len({r["core"] for r in records}) == 1
    assert [(r["run"],r["count"]) for r in records[:2]] == [("-1","16"),("-1","1")]
    return records[2:]


def audit(build, collect):
    reference = "aa/out/checks.csv" if build.startswith("leader") else "v84/out/stock-checks.csv"
    checks = {}
    for c in read(HERE.parent / reference):
        key = c["case"], int(c["pos"])
        assert checks.setdefault(key,c["sha256"]) == c["sha256"]
    inputs, hashes, phases = [], [], []
    mode = build.split("_")[0]
    records = calls(build)
    at = 0
    for run, case in enumerate(cases(build)):
        chunks = [64] if case == "code" else [128]*7+[104]
        ids = (HERE.parent / "v84/out" / f"{case}.ids").read_bytes()
        assert len(ids.split()) == sum(chunks)
        if collect:
            assert (OUT / f"{case}.ids").read_bytes() == ids
        inputs.append(f"{run} cal {case} {sum(chunks)} 0 {mode} 1")
        previous = -1
        for phase, first, lengths in (("prefill",0,chunks), ("generation",8,[1]*16)):
            part = records[at:at+len(lengths)]
            at += len(lengths)
            for pos, (row, n) in enumerate(zip(part,lengths,strict=True), first):
                assert row["mode"] == mode and int(row["run"]) == run and int(row["pos"]) == pos
                assert int(row["count"]) == n and int(row["input"]) == (previous if n==1 else -1)
                previous = int(row["top"])
                digest = checks[case,pos]
                if collect:
                    raw = (CACHE / f"{build}-{run}-{pos}.bin").read_bytes()
                    values = np.frombuffer(raw, dtype="<f4")
                    assert len(values)==248320 and np.isfinite(values).all() and values.argmax()==previous
                    assert sha256(raw).hexdigest()==digest, (build, run, pos)
                hashes.append(dict(build=build, case=case, pos=pos, top=previous, sha256=digest))
            times = {key:sum(float(r[key]) for r in part) for key in ("busy","wall","steal","majflt")}
            phases.append(dict(build=build, case=case, phase=phase, tokens=sum(lengths),
                               busy_s=f"{times['busy']:.2f}", wall_s=f"{times['wall']:.9f}",
                               steal_s=f"{times['steal']:.2f}", majflt=int(times["majflt"]),
                               busy_tps=f"{sum(lengths)/times['busy']:.6f}",
                               wall_tps=f"{sum(lengths)/times['wall']:.6f}"))
    assert at == len(records)
    assert (OUT / f"{build}.plan").read_text().splitlines() == inputs
    return hashes, phases


def audit_excluded():
    archive = {int(r["pos"]):r["sha256"] for r in read(HERE.parent / "v84/out/stock-checks.csv")
               if r["case"] == "code"}
    rows = read(OUT / "excluded.csv")
    partial = read(OUT / "stock_incomplete.csv")[2:]
    assert [int(r["pos"]) for r in partial] == [0,*range(8,19)]
    for reason, expected in (("oom", [0,*range(8,19)]), ("timing_lost", [0,*range(8,24)])):
        subset = [r for r in rows if r["reason"] == reason]
        assert [int(r["pos"]) for r in subset] == expected
        assert all(r["sha256"] == archive[int(r["pos"])] for r in subset)
    assert len(rows) == 29


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    collect = cli.parse_args().collect
    audit_excluded()
    hashes, phases = [], []
    for build in BUILDS:
        h, p = audit(build, collect)
        hashes.extend(h)
        phases.extend(p)
    assert len({r["core"] for b in BUILDS for r in calls(b)}) == 1
    check_file("checks.csv",hashes,collect)
    check_file("phases.csv",phases,collect)
    print("Verified",len(hashes),"saved digests and",len(phases),"phases against A/A and V84")
