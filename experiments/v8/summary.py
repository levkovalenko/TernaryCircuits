"""Audit the candidate and operation counts without NumPy."""
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("v7", "swap", "rare", "both")


def groups_for(name):
    key = lambda r: (int(r["block"]), r["kind"], int(r["group"]))
    baseline = "early" if name == "block0" else "early_holdout"
    with (HERE.parent / "v7" / "out" / f"{baseline}.csv").open() as f:
        refs = {key(r): r for r in csv.DictReader(f)}
    data = {}
    with (HERE / "out" / f"{name}.csv").open() as f:
        for r in csv.DictReader(f):
            group = data.setdefault(key(r), {})
            mode = r["mode"]
            assert mode not in group
            group[mode] = {k:int(v) for k,v in r.items()
                           if k not in ("kind","plan_sha256","mode")}
            if mode == "v7":
                ref = refs[key(r)]
                for k in ("edges", "ops", "live", "plan_sha256"):
                    assert r[k] == ref[k]
    assert data.keys() == refs.keys()
    for key_, plans in data.items():
        assert tuple(plans) == MODES
        for mode, r in plans.items():
            assert r["depth"] == 7
            assert r["candidates"] == plans["v7"]["candidates"]
            assert r["ops"] + r["edges"] == plans["v7"]["ops"] + plans["v7"]["edges"]
            if mode in ("swap","both"):
                old = plans["v7" if mode == "swap" else "rare"]
                assert r["edges"] == old["edges"] + r["swaps"] + r["fills"]
        # Offline choice among four exact plans, including the original.
        winner = min(MODES, key=lambda x:(plans[x]["ops"], plans[x]["live"]))
        plans["best"] = dict(plans[winner], winner=winner)
    return data


def describe(block, groups):
    assert len(groups) == 176
    total = sum(g["v7"]["ops"] for g in groups)
    print(f"Block {block} ({len(groups)} groups)")
    for mode in (*MODES,"best"):
        rows = [g[mode] for g in groups]
        ops = sum(r["ops"] for r in rows)
        peak = max(r["live"] for r in rows)
        resident = max(r["dictionary"] + 128 + r["live"] for r in rows)
        wins = sum(g[mode]["ops"] < g["v7"]["ops"] for g in groups)
        print(f"{mode:4} {ops:,} saved {total-ops:,} ({100*(1-ops/total):.4f}%)"
              f" improved {wins} peak pairs {peak:,} with dictionary and inputs {resident:,}")
    print("best by group", dict(Counter(g["best"]["winner"] for g in groups)))
    print("extra bytes in six-index format", 12*(total-ops))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    results = {**groups_for("block0"), **groups_for("holdout")}
    assert len(results) == 528
    for b in (0,31,63):
        describe(b, [v for k,v in results.items() if k[0] == b])
