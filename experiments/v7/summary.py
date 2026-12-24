"""Cross-check per-group counts and archived plans with the standard library."""
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

OUT = Path(__file__).resolve().parent / "out"


def load(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def report(name, blocks):
    late = load(name)
    early = load("early" if name == "block0" else "early_holdout")
    keys = [(str(b), kind, str(g)) for kind,n in [("pair",40),("down",136)]
            for g in range(n) for b in blocks]
    assert len(late) == len(early) == len(keys)
    for key, a, b in zip(keys, late, early):
        for row in (a, b):
            assert (row["block"], row["kind"], row["group"]) == key
            assert row["depth"] == "7"
        assert int(a["v6"]) - int(a["v7"]) == int(a["added"])
        assert int(a["v6"]) - int(b["ops"]) == int(b["edges"]) - int(a["v6_edges"])
    if name == "block0":
        with ZipFile(OUT / "deltas.zip") as z:
            assert len(z.namelist()) == len(keys)
            for row in late:
                data = z.read(f"{row['kind']}-{int(row['group']):03d}.dat")
                assert len(data) == 12 * int(row["added"])
                assert hashlib.sha256(data).hexdigest() == row["delta_sha256"]
    for block in blocks:
        pairs = [(a, b) for a, b in zip(late, early) if int(a["block"]) == block]
        print(f"Block {block} ({len(pairs)} groups)")
        before = sum(int(a["v6"]) for a,b in pairs)
        for label, src, col, live in [("v6",0,"v6","live6"), ("late",0,"v7","live7"),
                                      ("early",1,"ops","live")]:
            total = sum(int(pair[src][col]) for pair in pairs)
            peak = max(int(pair[src][live]) for pair in pairs)
            resident = max(128 + int(pair[0]["dictionary"]) + int(pair[src][live])
                           for pair in pairs)
            wins = sum(int(pair[src][col]) < int(pair[0]["v6"]) for pair in pairs)
            print(f"{label:5} {total:,} saved {before-total:,} ({100*(1-total/before):.4f}%)"
                  f"  improved {wins}  peak pairs {peak:,}  with inputs and dictionary {resident:,}")
        print("early beats late", sum(int(b["ops"]) < int(a["v7"]) for a,b in pairs))
        print("max donor readers", max(int(b["readers"]) for a,b in pairs))
        print("additional plan bytes", 12*sum(int(b["edges"])-int(a["v6_edges"]) for a,b in pairs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    report("block0", [0])
    report("holdout", [31, 63])
    for kind in ("pair", "down"):
        rows = [r for r in load("pilot") if r["kind"] == kind]
        assert len(rows) == 4
        a, b = [sum(int(r[field]) for r in rows) for field in ("depth7", "depth8")]
        print(f"Depth pilot {kind}: {a:,} -> {b:,} ({100*(1-b/a):.4f}%)")
