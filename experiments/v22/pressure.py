"""Summarize Linux per-vCPU counters collected between successive output rows."""
from report import OUT,performance,selected
import csv


def report():
    with (OUT/"cpu.csv").open() as f:
        rows=list(csv.DictReader(f))
    modes=[*("repeat-"+m for m in selected()),"circuit"]
    assert {r["label"] for r in rows}==set(modes)
    print("mode steps decode_s sampled_s steal_s steal_fraction user_s system_s")
    for mode in modes:
        sample=[r for r in rows if r["label"]==mode]
        assert [int(r["pos"]) for r in sample]==list(range(1,7))
        def seconds(name):
            return sum(int(r[name])/int(r["hz"]) for r in sample)
        wall=sum(float(r["wall_s"]) for r in sample)
        steal=seconds("steal")
        print(mode,len(sample),f"{6/performance(mode)[1]:.3f} {wall:.3f} {steal:.2f} {steal/wall:.1%}",
              f"{seconds('user'):.2f} {seconds('system'):.2f}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
