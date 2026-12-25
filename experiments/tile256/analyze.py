"""One vote per paired round. Weight shape costs by the number of applicable projections."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v71.policy import fit, header
from v25.report import read, write

MODES = ("adaptive", "rev4", "wide")
LENGTHS = (129, 232, 256)
TAIL = {"output.weight", *(f"blk.63.ffn_{part}.weight" for part in ("gate", "down", "up"))}


def passes(kernel, n):
    if kernel == "rev4":
        return 1
    if kernel == "pad2":
        return (n + 31) // 32
    assert kernel == "b32F"
    return n // 32 + (n % 32) // 16 + n % 16


def traffic(shapes, plan, n, single):
    total = single
    for (m, g), count in shapes.items():
        name = "b32F" if n == 1 else plan[m, g, n]
        total += 30*m*g*count*passes(name, n)
    return total


def layout():
    policy = HERE.parent / "v71"
    assert header(policy) == (policy / "out/pick.hpp").read_text()
    plan, _ = fit(policy)
    matrices = read(HERE.parent / "v17/out/matrices.csv")
    assert len({r["name"] for r in matrices}) == 401
    shapes = Counter((int(r["rows"]), int(r["groups"])) for r in matrices if r["name"] not in TAIL)
    single = sum(30*int(r["rows"])*int(r["groups"]) for r in matrices if r["name"] in TAIL)
    assert shapes.total() == 397 and len(shapes) == 7
    sizes = {n: traffic(shapes, plan, n, single) for n in (1, 104, 128)}
    assert sizes[1] == 5999616000
    return shapes, sizes, single


def summarize(rows, shapes):
    cells = defaultdict(dict)
    names = {}
    for r in rows:
        m, g, n, trial, j = (int(r[k]) for k in ("rows", "ng", "n", "round", "position"))
        arm = r["kernel"]
        assert (m, g) in shapes and n in LENGTHS and trial in range(6) and j in range(3)
        assert names.setdefault((m, g), r["matrix"]) == r["matrix"]
        assert arm == MODES[(trial//2 + (2-j if trial%2 else j)) % 3]
        group = cells[m, g, n, trial]
        assert arm not in group and int(r["values"]) == m*n
        assert float(r["wall"]) > 0 and int(r["majflt"]) >= 0
        group[arm] = float(r["wall"])
    assert len(cells) == 7*3*6 and all(len(g) == 3 for g in cells.values())
    output = []
    for n in LENGTHS:
        totals = [Counter() for _ in range(6)]
        def summarize_group(label, samples):
            for arm in MODES:
                ratios = [100*(r["adaptive"]/r[arm]-1) for r in samples]
                rev = [100*(r["rev4"]/r[arm]-1) for r in samples]
                output.append(dict(n=n, matrix=label, kernel=arm,
                                   wall_ms=f"{1000*median(r[arm] for r in samples):.5f}",
                                   vs_v71=f"{median(ratios):.3f}", low=f"{min(ratios):.3f}",
                                   high=f"{max(ratios):.3f}", wins=sum(x>0 for x in ratios),
                                   vs_rev4=f"{median(rev):.3f}", wins_rev4=sum(x>0 for x in rev)))
        for (m, g), count in sorted(shapes.items()):
            samples = [cells[m, g, n, i] for i in range(6)]
            for total, sample in zip(totals, samples, strict=True):
                for arm in MODES:
                    total[arm] += count*sample[arm]
            summarize_group(names[m, g], samples)
        summarize_group("weighted397", totals)
    return output


if __name__ == "__main__":
    shapes, sizes, single = layout()
    print("Logical V71 bytes", sizes, "tail", single, "1000 tokens", sizes[128]*7+sizes[104])
    matrices = set()
    for inputs, summary in (("sweep", "summary"), ("late", "late_summary")):
        raw = read(HERE / f"out/{inputs}.csv")
        names = {r["matrix"] for r in raw}
        assert len(names) == 7 and not names.intersection(matrices | TAIL)
        matrices.update(names)
        result = summarize(raw, shapes)
        target = HERE / f"out/{summary}.csv"
        if sys.argv[1:] == ["--collect"]:
            write(target, result)
        assert read(target) == [{k: str(v) for k, v in r.items()} for r in result]
        print(len(raw), "timings,", sum(int(r["values"]) for r in raw), "verified FP32 outputs,",
              sum(int(r["majflt"]) for r in raw), "major faults")
        for row in result:
            if row["matrix"] == "weighted397":
                print(*row.values())
