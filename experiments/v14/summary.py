"""Audit data and reproduce the tables without native libraries."""
import csv
from pathlib import Path

OUT=Path(__file__).resolve().parent/"out"
CAPS=(0,1,3,7,15,31,63,95,127,128)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report():
    small=read(OUT/"exact.csv")
    assert len(small)==30
    for n in (3,4):
        for name in ("uniform","pair","down"):
            x=[r for r in small if r["sample"]==name and int(r["n"])==n]
            assert [int(r["budget"]) for r in x]==list(range(5))
            assert all(int(r["tree"])>=int(r["dag"]) for r in x)
            print(n,name,"tree/dag",*(r["tree"]+"/"+r["dag"] for r in x))
    for name,blocks in (("block0",[0]),("holdout",[31,63])):
        rows=read(OUT/f"{name}.csv")
        depth=read(OUT/f"depth-{name}.csv")
        hist=read(OUT.parent.parent/f"v13/out/local-{name}.csv")
        key=lambda r:(int(r["block"]),r["kind"],int(r["group"]))
        baseline={(key(r),int(r["width"])):int(r["ops"]) for r in hist}
        groups={(b,t,g) for b in blocks for t,n in (("pair",40),("down",136))
                for g in range(n)}
        assert len(depth)==len(groups) and {key(r) for r in depth}==groups
        assert len(rows)==len(groups)*len(CAPS)
        for r in depth:
            k=8 if r["kind"]=="pair" else 7
            assert int(r["ops"])==baseline[key(r),k]==int(r["built"])+int(r["terms"])-int(r["rows"])
            assert 0<=int(r["balanced_over7"])<=int(r["chain_over7"])<=int(r["rows"])
        seen=set()
        for r in rows:
            e=int(r["edges"])
            ix=(key(r),e)
            assert ix not in seen and key(r) in groups and e in CAPS
            seen.add(ix)
            naive=int(r["naive"])
            assert naive==baseline[key(r),1]
            assert int(r["path"])<=int(r["tree_edges"])<=e
            assert int(r["distinct"])<=int(r["tree_edges"])
            assert int(r["bound"])<=int(r["tree"])<=naive
            assert int(r["local"])<=min(int(r["star"]),int(r["tree"]))
            if e==128:
                assert int(r["local"])==baseline[key(r),2]
            if e==0:
                assert all(int(r[c])==naive for c in ("bound","local","star","tree"))
        for b in blocks:
            print("block",b,"edges lower_bound star tree independent_pairs longest_path")
            for e in CAPS:
                x=[r for r in rows if key(r)[0]==b and int(r["edges"])==e]
                print(e,*(sum(int(r[t]) for r in x) for t in ("bound","star","tree","local")),
                      max(int(r["path"]) for r in x))
            x=[r for r in depth if key(r)[0]==b]
            print("catalog rows ops chain_over7 balanced_over7 chain_max balanced_max")
            print(*(sum(int(r[t]) for r in x) for t in ("rows","ops","chain_over7","balanced_over7")),
                  *(max(int(r[t]) for r in x) for t in ("chain_max","balanced_max")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
