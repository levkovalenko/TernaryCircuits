"""One load per layout. Keep both active and observed times separate."""
import sys
from pathlib import Path


root=Path(__file__).resolve().parent
cache=root/"cache"
out=root/"out"
sys.path.insert(0,str(root.parent))
from v25.report import read
from v39.report import validate

def layout(mode):
    rows=read(root.parent/"v17/out/matrices.csv")
    assert len(rows)==401
    with (out/f"{mode}.plan").open() as f:
        plan={(r,g):i for r,g,i in (map(int,line.split()) for line in f)}
    assert len(plan)==8
    result=[]
    for row in rows:
        key=int(row["rows"]),int(row["groups"])
        route=plan[key]
        result.append(dict(name=row["name"],route=str(route),
                           bytes=str(key[0]*key[1]*(34 if route<2 else 28))))
    assert sum(int(x["bytes"]) for x in result)<={"compact":5600000000,"auto40":6000000000,"free":6800000000,"block":6800000000,"again":5600000000}[mode]
    return result

def one(mode,collect):
    validate(root,mode,collect,"auto40",layout(mode))

if __name__=="__main__":
    if "--controls" in sys.argv:
        for name,route in [("block",1),("again",4)]:
            assert all(int(x["route"])==route for x in layout(name))
            one(name,False)
        sys.exit(0)
    if "--collect" in sys.argv:
        one(sys.argv[1],True)
    else:
        for name in ("auto40","compact","free"): one(name,False)
