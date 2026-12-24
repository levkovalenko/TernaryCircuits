"""Reproduce the v22 summary from timing and verification records."""
import csv
from statistics import median
from measure import HERE,MODES,IDS

OUT=HERE/"out"


def performance(mode):
    label=mode
    mode=label.removeprefix("repeat-")
    with (OUT/f"{label}.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert [(int(r["run"]),int(r["pos"])) for r in rows]==[(-1,0),(-1,1)]+[(0,i) for i in range(7)]
    assert [int(r["input"]) for r in rows]==[-1,IDS[0],-1,*IDS]
    assert all(r["mode"]==mode and int(r["threads"])==1 and float(r["seconds"])>0
               and int(r["count"])==(5 if r["pos"]=="0" else 1) for r in rows)
    stats=(OUT/f"{label}.txt").read_text().split()
    attrs=dict(zip(stats[::2],stats[1::2]))
    assert attrs["mode"]==mode and int(attrs["checked_passes"])==(9 if mode.startswith(("v2","v19")) else 0)
    seconds=[float(r["seconds"]) for r in rows[3:]]
    return (5/float(rows[2]["seconds"]),6/sum(seconds),median(seconds),min(seconds),max(seconds),
            int(attrs["peak_rss_KiB"])/2**20,float(attrs["load_seconds"]),[r["top"] for r in rows[2:]])


def selected():
    best=max((mode for mode in MODES if mode not in ("stock","vnni")),
             key=lambda name:performance(name)[1])
    return [mode for mode in reversed(MODES) if mode in (best,"stock","vnni")]


def report():
    with (OUT/"logits.csv").open() as f:
        checks=list(csv.DictReader(f))
    names=[*MODES,*("repeat-"+m for m in selected()),"circuit"]
    assert len(checks)==7*len(names)
    base=performance("vnni")
    ref=[r["sha256"] for r in checks if r["mode"]=="vnni"]
    print("mode pp_tps tg_tps median_ms min_ms max_ms rss_GiB load_s top1_vs_vnni identical_vs_vnni max_abs min_cos")
    for mode in names:
        pp,tg,med,lo,hi,rss,load,top=performance(mode)
        ver=[r for r in checks if r["mode"]==mode]
        assert [int(r["pos"]) for r in ver]==list(range(7))
        assert [r["top"] for r in ver]==top
        assert all((r["sha256"]==h)==bool(int(r["identical"])) for r,h in zip(ver,ref))
        identical=sum(int(r["identical"]) for r in ver)
        if mode.startswith("repeat-"):
            assert [r["sha256"] for r in ver]==[r["sha256"] for r in checks if r["mode"]==mode[7:]]
        match=sum(x==y for x,y in zip(top,base[-1]))
        diff=max(float(r["max_abs"]) for r in ver)
        cos=min(float(r["cosine"]) for r in ver)
        print(f"{mode} {pp:.5f} {tg:.5f} {1000*med:.1f} {1000*lo:.1f} {1000*hi:.1f} "
              f"{rss:.3f} {load:.2f} {match}/7 {identical}/7 {diff:.7g} {cos:.8f}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
