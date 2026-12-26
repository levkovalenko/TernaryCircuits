"""Small per-process checks before the next independent reload."""
import csv
from pathlib import Path
import sys

from plan import keys

def check(label):
    files=Path("cache")
    with (Path("out")/f"{label}.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["run"]!="-1"]
    for i,k in enumerate(keys(label)):
        steps=[r for r in rows if int(r["run"])==i]
        ref_id=keys("ref0").index(k)
        assert len(steps)==(24 if k=="legacy" else 25)
        ids=(files/f"{label}-{i}.ids").read_bytes()
        source=Path("../v58/out/prompt.ids") if k=="legacy" else files/f"stock-{ref_id}.ids"
        assert ids==source.read_bytes()
        for row in steps:
            pos=row["pos"]
            data=(files/f"{label}-{i}-{pos}.bin").read_bytes()
            assert len(data)==248320*4
            if not label.startswith("stock"):
                assert data==(files/f"ref0-{ref_id}-{pos}.bin").read_bytes(),(label,k,pos)

if __name__=="__main__":
    check(sys.argv[1])
