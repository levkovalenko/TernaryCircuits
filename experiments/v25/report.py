"""Validate the full stream and summarize paired phases, including slow runs."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(root, order, collect=False):
    out = root / "out"
    cache = root / "cache"
    raw = read(out / "a.csv")
    control = root.parent / "v23/out"
    ref = [r for r in read(control / "vnni-2.csv") if r["run"] == "0"]
    hashes = {r["logits_sha256"] for r in read(control / "checks.csv") if r["mode"] == "vnni"}
    assert len(hashes) == 1
    modes = list(dict.fromkeys(order))
    n = len(modes)
    assert len(order) == 6*n and len(raw) == 2*n+7*len(order)
    assert len({r["core"] for r in raw}) == 1
    for start in range(0,len(order),n):
        assert sorted(order[start:start+n]) == sorted(modes)
    assert [(r["mode"], r["run"], r["pos"]) for r in raw[:2*n]] == [
        (mode, "-1", str(pos)) for mode in modes for pos in range(2)]
    if collect:
        log = (cache / "a.log").read_text()
        assert log.count("TC25 calls=401 built=257 reused=144") == (44*2 if "share" in modes else 0)
        if "v19" in modes:
            assert log.count("TC22 calls=401 built=401 reused=0") == 88
    else:
        saved = read(out / "checks.csv")
        assert len(saved) == len(order)
    phases, checks = [], []
    for run, mode in enumerate(order):
        rows = raw[2*n+7*run:2*n+7*(run+1)]
        assert all(r["mode"] == mode and int(r["run"]) == run for r in rows)
        for key in ("pos","count","input","top"):
            assert [r[key] for r in rows] == [r[key] for r in ref]
        if collect:
            h = sha256()
            for pos in range(7):
                data = (cache / f"a-{run+n}-{run}-{pos}.bin").read_bytes()
                assert len(data) == 248320*4
                h.update(data)
            digest = h.hexdigest()
        else:
            digest = saved[run]["logits_sha256"]
        assert digest in hashes
        checks.append(dict(mode=mode,run=run,logits_sha256=digest))
        for phase, tokens, subset in [("prefill",5,rows[:1]),("decode",6,rows[1:])]:
            sums = {k:round(sum(float(r[k]) for r in subset),9)
                    for k in ("wall","busy","steal","idle","irq","queue","majflt")}
            phases.append(dict(mode=mode,round=1+run//n,run=run,phase=phase,
                active_tps=tokens/sums["busy"],wall_tps=tokens/sums["wall"],**sums))
    if collect:
        write(out / "checks.csv", checks)
        write(out / "phases.csv", phases)
    else:
        assert saved == [{k:str(v) for k,v in row.items()} for row in checks]
        assert read(out / "phases.csv") == [{k:str(v) for k,v in row.items()} for row in phases]
    for phase in ("prefill","decode"):
        print(phase, "median [min, max], paired median change vs first, wins")
        for key in ("active_tps","wall_tps"):
            for mode in modes:
                rates = [r[key] for r in phases if r["phase"]==phase and r["mode"]==mode]
                if mode == modes[0]:
                    base = rates
                delta = [(a/b-1)*100 for a,b in zip(rates,base)]
                print(f"{mode:7} {key:10} {median(rates):.4f} [{min(rates):.4f}, {max(rates):.4f}] "
                      f"{median(delta):+.2f}% {sum(x>0 for x in delta)}/6")
    print(len(checks), "passes match v23 VNNI", hashes.pop())


if __name__ == "__main__":
    report(Path(__file__).resolve().parent,
           "vnni share block share block vnni block vnni share block share vnni vnni block share share vnni block".split(),
           "--collect" in sys.argv)
