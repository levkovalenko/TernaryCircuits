"""Audit the recorded aggregates without model downloads."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    keyed = {(int(r["block"]), r["kind"], int(r["group"]), int(r["height"])): r
             for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def report(name, blocks):
    data = read(HERE/"out"/name)
    refs = read(HERE.parent/"v15"/"out"/("refs-"+name))
    ops = read(HERE.parent/"v15"/"out"/("product-"+name))
    groups = [(kind, g) for kind, count in (("down", 136), ("pair", 40)) for g in range(count)]
    assert data.keys() == refs.keys() == ops.keys() == {
        (b, k, g, h) for b in blocks for k, g in groups for h in (7, 8)}
    for b in blocks:
        for h in (7, 8):
            totals = {}
            for k, g in groups:
                key = b, k, g, h
                r = {field: int(v) for field, v in data[key].items() if field != "kind"}
                for field in ("rows", "nnz", "distinct", "minimum", "general", "uniform",
                              "matched", "local", "independent", "repeats", "whole",
                              "built", "reused", "construct"):
                    assert r[field] == int(data[b, k, g, 7][field])
                assert r["rows"] == r["distinct"] == (5120 if k == "down" else 34816)
                assert r["minimum"] > 64
                assert r["general"] == r["rows"] + r["minimum"] - 2
                assert r["whole"] == r["local"] + r["independent"] - r["repeats"]
                assert r["construct"] == r["built"] + r["independent"] - r["reused"]
                assert r["local"] <= r["built"] and r["repeats"] >= r["reused"]
                assert r["ops"] == int(ops[key]["ops"])
                assert r["paid"] == int(refs[key]["built"])
                assert r["ops"]+r["paid"]+r["rows"] == int(refs[key]["direct_refs"])
                assert r["general"] <= r["fixed"] <= r["ops"]
                assert 0 < r["runs"] <= r["paid"]
                for field, value in r.items():
                    totals[field] = totals.get(field, 0)+value
            t = totals
            assert t["rows"] == 2088960
            naive = t["nnz"]-t["rows"]
            if h == 7:
                print(f"block={b} dense={128*t['rows']} nnz={t['nnz']} naive={naive} "
                      f"general={t['general']} matched={t['matched']} uniform={t['uniform']}")
                print(f"  local={t['local']} independent={t['independent']} "
                      f"repeats={t['repeats']} whole={t['whole']} PTQ_payload={26*t['rows']}")
                print(f"  built={t['built']} reused={t['reused']} construct={t['construct']} "
                      f"gap={t['construct']-t['whole']}")
            print(f"  H={h} ops={t['ops']} ratio={naive/t['ops']:.4f} "
                  f"paid={t['paid']} fixed={t['fixed']} runs={t['runs']}")
            print(f"    plain={t['plain']} raw1={t['raw1']} col1={t['col1']} run1={t['run1']}")
        best = sum(min(int(data[b,k,g,h]["fixed"]) for h in (7, 8)) for k, g in groups)
        print(f"  fixed with per-group choice={best}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report("block0.csv", (0,))
    report("holdout.csv", (31, 63))
