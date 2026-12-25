"""Non-overlapping wall time, from a single CPU worker. Q8 is inside matmul."""
from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import groupby
import lzma

from calls import HERE, OUT, calls, cases, read, check_file

WEIGHTS = {r["name"] for r in read(HERE.parent / "v17/out/matrices.csv")}
CATEGORIES = {
    "ffn_gate": "gate_up", "ffn_up": "gate_up", "ffn_down": "down",
    "attn_qkv": "qkv", "attn_q": "qkv", "attn_k": "qkv", "attn_v": "qkv",
    "attn_output": "attn_out", "attn_gate": "attn_gate", "ssm_out": "ssm_out",
    "output": "vocab",
}


def classify(op, name, src):
    if op == "MUL_MAT":
        if src in WEIGHTS:
            return CATEGORIES[src.split(".")[-2]]
        if src.startswith("prism.hadamard."):
            return "hadamard"
        if src.endswith((".ssm_alpha.weight", ".ssm_beta.weight")):
            return "ssm"
        raise ValueError(f"Unknown matrix {src}")
    if op in ("SSM_CONV", "GATED_DELTA_NET", "SSM_SCAN"):
        return "ssm"
    if op in ("RMS_NORM", "L2_NORM", "NORM"):
        return "norm"
    if op == "FLASH_ATTN_EXT":
        return "attention"
    if op == "ROPE":
        return "rope"
    if op in ("CPY", "CONT", "CONCAT", "SET_ROWS", "GET_ROWS"):
        return "data"
    if op == "GLU" and name.startswith("ffn_swiglu"):
        return "swiglu"
    return "elementwise"


def split_ns(start, end, q8, prev):
    assert prev <= start <= end and 0 <= q8 <= end-start
    return end-start-q8, q8


def events(stream, records):
    previous = 0
    by_call = groupby(csv.reader(stream, delimiter="\t"), key=lambda row: (row[0], row[1]))
    for ((run,pos), group), record in zip(by_call, records, strict=True):
        assert (run,pos) == (record["run"],record["pos"])
        durations = Counter()
        weights = set()
        count = fused_count = 0
        for row in group:
            _,_,op,name,src,kind,fused,t0,t1,q8 = row
            start,end,pack = int(t0),int(t1),int(q8)
            compute,pack = split_ns(start,end,pack,previous)
            previous = end
            count += 1
            fused_count += int(fused)
            if op == "MUL_MAT" and kind == "ptq1_0":
                assert src in WEIGHTS and src not in weights and pack > 0
                weights.add(src)
                durations["q8"] += pack
            else:
                assert pack == 0
            durations[classify(op,name,src)] += compute
        assert weights == WEIGHTS and len(weights)==401
        wall = round(float(record["wall"])*1e9)
        durations["outside"] = wall - sum(durations.values())
        assert durations["outside"] >= 0
        yield int(run), int(pos), wall, count, fused_count, durations


def budget(t, total):
    assert 0 <= t < total
    f = t / total
    return 100*f, 1/(1-f/2), 1/(1-f)


def summarize(build, stream):
    entries, summary = [], []
    totals = {}
    for run, pos, wall, count, fused, ns in events(stream, calls(build)):
        key = cases(build)[run]
        phase = "prefill" if pos < 8 else "generation"
        assert sum(ns.values()) == wall
        totals.setdefault((key,phase), []).append(ns)
        entries.append(dict(build=build, case=key, pos=pos, wall_ns=wall, events=count,
                            fused_extra=fused, **dict(sorted(ns.items()))))
    for (key,phase), samples in totals.items():
        total = sum(samples, Counter())
        wall = sum(total.values())
        for group, spent in total.most_common():
            share, twice, ideal = budget(spent,wall)
            summary.append(dict(build=build, case=key, phase=phase, group=group, calls=len(samples),
                                wall_ns=spent, pct=f"{share:.5f}", speedup_2x=f"{twice:.6f}",
                                limit=f"{ideal:.6f}", saved_ms_per_call_2x=f"{spent/2e6/len(samples):.5f}"))
    return entries, summary


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    collect = cli.parse_args().collect
    entries, summary = [], []
    for build in ("leader_trace", "stock_trace"):
        with lzma.open(OUT / f"{build}.tsv.xz", "rt") as stream:
            per_call, profile = summarize(build, stream)
            entries.extend(per_call)
            summary.extend(profile)
    check_file("nodes.csv",entries,collect)
    check_file("budget.csv",summary,collect)
    print("Verified",sum(e["events"] for e in entries),"timed groups,",len(entries)*401,"projections")
