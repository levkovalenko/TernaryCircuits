"""Recompute the same-build block comparison with the original v23 harness."""
from pathlib import Path
import sys
from statistics import median
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v39.report import validate,read
def one(mode,collect):
    weights=[]
    assert mode in ("repeat","block25","plain42","plain25")
    for r in read(root.parent/"v17/out/matrices.csv"):
        n=int(r["rows"])*int(r["groups"])
        weights.append(dict(name=r["name"],route="5" if mode in ("repeat","plain42") else "1",
                            bytes=str(n*(30 if mode in ("repeat","plain42") else 34))))
    validate(root,mode,collect,"auto40",weights)
def totals(labels):
    for label in labels:
        data=read(root/"out"/f"{label}.csv")
        print(label,"median total seconds busy, wall",
              *(round(median(sum(float(r[k]) for r in data if r['run']==str(i)) for i in range(3)),4)
                for k in ("busy","wall")))

if __name__=="__main__":
    if "--plain" in sys.argv:
        for mode in ("plain42","plain25"): one(mode,False)
        totals(("plain42-phases","plain25-phases"))
    elif "--collect" in sys.argv: one(sys.argv[1],True)
    else:
        for mode in ("block25","repeat"): one(mode,False)
        totals(("phases","block25-phases","repeat-phases"))
