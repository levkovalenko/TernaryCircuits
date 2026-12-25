"""Reconstruct the archived factorial comparison. No candidate selection or fitting."""
from decimal import Decimal
from pathlib import Path
from statistics import median
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v25.report import read, write

V84 = HERE.parent / "v84/out"
ARMS = ("v71", "v82", "v83", "v84")
PARENT = dict(zip(ARMS, ("v71", "v82", "v71", "v82"), strict=True))
CASES = ("ru", "en", "code", "fresh", "legacy")


def contrast(t0, ta, tb, tab):
    """Time saved by each method, both, and excess over additivity."""
    a, b, joint = t0 - ta, t0 - tb, t0 - tab
    return a, b, joint, joint - a - b


def load_phases():
    result = {}
    for label in ("stock", "mixed", "long", "original", "legacy"):
        path = HERE.parent / "v58/out/phases.csv" if label == "legacy" else V84 / f"{label}-phases.csv"
        for r in read(path):
            if r["version"] not in (*ARMS, "stock") or (label == "legacy" and r["version"] != "stock"):
                continue
            key = (r.get("case", "legacy"), r["version"], r["phase"], int(r["run"]))
            assert key not in result and 0 <= key[-1] < 9
            assert int(r["tokens"]) == (16 if key[2] == "decode" else length(key[0]))
            for timer, speed in (("busy", "active_tps"), ("wall", "wall_tps")):
                assert abs(float(r[timer]) * float(r[speed]) - int(r["tokens"])) < 1e-8
            result[key] = r
    return result


def length(case):
    return 1000 if case in ("fresh", "legacy") else 64


def analyze():
    phases = load_phases()
    pairs, rates = [], []
    for case in CASES:
        n = length(case)
        pre, gen = (2, 2) if n == 64 else (1, 4)
        for timer in ("busy", "wall"):
            def seconds(arm, phase, r):
                return Decimal(phases[case, arm, phase, r][timer])

            # Both generation algorithms replay the first snapshot of each parent.
            # Only matched prefill rounds enter full-time comparisons.
            for r in range(gen):
                g = [seconds(arm, "decode", r) for arm in ARMS]
                ga, gb, gj, extra = contrast(*g)
                pa = joint = ""
                if r < pre:
                    p = [seconds(PARENT[arm], "prefill", r) for arm in ARMS]
                    pa = p[0] - p[1]
                    a, b, joint, interaction = contrast(*(x+y for x, y in zip(p, g, strict=True)))
                    assert (a, b, joint, interaction) == (pa+ga, gb, pa+gj, extra)
                pairs.append(dict(case=case, clock=timer, run=r, pre_A_s=pa, gen_A_s=ga,
                                  gen_B_s=gb, gen_B_after_A_s=g[1]-g[3],
                                  gen_AB_s=gj, excess_s=extra, total_AB_s=joint))
            for phase in ("prefill", "decode"):
                values = {}
                for arm in ("stock", *ARMS):
                    src = PARENT.get(arm, arm) if phase == "prefill" else arm
                    durations = [Decimal(r[timer]) for (k, m, f, _), r in phases.items()
                                 if (k, m, f) == (case, src, phase)]
                    if arm != "stock":
                        assert len(durations) == (pre if phase == "prefill" else gen)
                    values[arm] = [(n if phase == "prefill" else 16)/t for t in durations]
                for arm, speeds in values.items():
                    x = median(speeds)
                    rates.append(dict(case=case, clock=timer, phase=phase, version=arm,
                                      n=len(speeds), min=f"{min(speeds):.6f}", median=f"{x:.6f}",
                                      max=f"{max(speeds):.6f}", vs_prism=f"{x/median(values['stock']):.6f}",
                                      vs_leader_pct=f"{100*(x/median(values['v71'])-1):.6f}"))
    return pairs, rates


def render(pairs, rates):
    print("# V89 · Взаимодействие двух изменений в V84\n")
    print("Экономия в секундах за 16 шагов генерации. Для каждого столбца показана медиана "
          "парных разностей. Диапазон охватывает все раунды данного входа.\n")
    for timer, title in (("busy", "Занятый CPU"), ("wall", "Реальное время")):
        print(f"## {title}\n")
        print("| Вход | Раундов | B после V71 | B после V82 | Разность эффектов | Мин … макс |")
        print("|---|---:|---:|---:|---:|---:|")
        for key in CASES:
            group = [r for r in pairs if r["clock"] == timer and r["case"] == key]
            before, after, extra = ([r[col] for r in group] for col in ("gen_B_s","gen_B_after_A_s","excess_s"))
            print(f"| {key} | {len(group)} | {median(before):+.3f} | {median(after):+.3f} | "
                  f"{median(extra):+.3f} | {min(extra):+.3f} … {max(extra):+.3f} |")
        for key in CASES:
            print(f"\n### {key} · {length(key)} токенов\n")
            print("| Вариант | Prefill | × Prism | Δ V71 | Generation | × Prism | Δ V42 |")
            print("|---|---:|---:|---:|---:|---:|---:|")
            for arm, label in zip(("stock", *ARMS), ("Prism", "V71 + V42", "V82", "V83 ≈", "V84 ≈"), strict=True):
                cols = [label]
                for phase in ("prefill", "decode"):
                    r, = [v for v in rates if (v["case"], v["clock"], v["version"], v["phase"]) ==
                          (key, timer, arm, phase)]
                    cols += [f"{float(r['median']):.3f}", f"{float(r['vs_prism']):.2f}×",
                             f"{float(r['vs_leader_pct']):+.2f}%"]
                print("| " + " | ".join(cols) + " |")
        print()
    print("Единица скорости — токены/с. Все замеры архивные. Для legacy использована Prism из V58. "
          "V83 и V84 делят prefill с V71 и V82 соответственно. [Методика и выводы](README.md)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect", action="store_true")
    pairs, rates = analyze()
    collect = cli.parse_args().collect
    for name, rows in (("pairs", pairs), ("rates", rates)):
        file = HERE / "out" / f"{name}.csv"
        if collect:
            write(file, rows)
        assert read(file) == [{k: str(v) for k, v in row.items()} for row in rows]
    render(pairs, rates)
