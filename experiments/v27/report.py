"""Paired prefill ablation. Compare each run to the same-round control."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
cache = here / "cache"
out = here / "out"
control = "fcc75378da8a7cc74cdac1abc17e8f5a3fdadfd12ad36d5c99530b576a67c119"
modes = ["vnni", "share", "solo", "block"]


def read(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


raw = read("a.csv")
assert len(raw) == 36 and len({r["core"] for r in raw}) == 1
assert all(r["count"]=="5" and r["pos"]=="0" and r["top"]=="11751" for r in raw)
assert [r["mode"] for r in raw[:4]] == modes and all(r["run"]=="-1" for r in raw[:4])
rows = raw[4:]
assert [int(r["run"]) for r in rows] == list(range(32))
for offset in range(4):
    assert Counter(r["mode"] for r in rows[offset::4]) == {m:2 for m in modes}
for i in range(0,32,4):
    assert sorted(r["mode"] for r in rows[i:i+4]) == sorted(modes)
if "--collect" in sys.argv:
    log = (cache / "a.log").read_text()
    assert log.count("TC25 calls=401 built=257 reused=144") == 18
    assert log.count("TC27 calls=401 built=401 reused=0") == 9
    checks = []
    for i,r in enumerate(rows):
        data = (cache / f"a-{4+i}-{i}-0.bin").read_bytes()
        digest = sha256(data).hexdigest()
        assert len(data)==248320*4 and digest == control
        checks.append([i,r["mode"],digest])
    with (out / "checks.csv").open("w", newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["run","mode","logits_sha256"])
        writer.writerows(checks)
assert read("checks.csv") == [dict(run=str(i),mode=r["mode"],logits_sha256=control)
                              for i,r in enumerate(rows)]
print("32 prefill outputs matched v23 vnni-2-0-0",control)
for key in ("busy","wall"):
    rates = {m:[5/float(r[key]) for r in rows if r["mode"]==m] for m in modes}
    print(key,"median [min, max] tokens/s")
    for mode,x in rates.items():
        print(f"{mode:6} {median(x):.4f} [{min(x):.4f}, {max(x):.4f}]")
    print("Paired changes, median and wins")
    for m,base in [("share","vnni"),("solo","vnni"),("block","vnni"),
                   ("block","share"),("block","solo")]:
        delta = [100*(x/y-1) for x,y in zip(rates[m],rates[base])]
        print(f"{m:5} vs {base:5} {median(delta):+.2f}% {sum(d>0 for d in delta)}/8")
