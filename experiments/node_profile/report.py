"""Generate phase comparisons and ranked profiles. All node shares use monotonic wall time."""
from statistics import median
from calls import HERE, OUT, read, cases

NAMES = {"leader": "V71 + V42", "stock": "Prism"}
GROUPS = {
    "gate_up": "FFN gate + up", "down": "FFN down", "qkv": "Q, K, V и QKV",
    "attn_out": "Выход внимания", "attn_gate": "Гейт внимания", "ssm_out": "Выход SSM",
    "vocab": "Словарь", "hadamard": "Матрицы Адамара", "ssm": "SSM и Gated DeltaNet",
    "norm": "Нормировки с объединёнными операциями", "attention": "Flash Attention",
    "rope": "RoPE", "data": "Копирование, выборка и объединение",
    "swiglu": "FFN SwiGLU", "elementwise": "Прочие поэлементные",
    "q8": "Подготовка Q8", "outside": "Вне таймеров узлов",
}
PHASES = {"prefill": "Prefill", "generation": "Generation"}
phases = {(r["build"],r["case"],r["phase"]):r for r in read(OUT / "phases.csv")}
old = [r for r in read(HERE.parent / "v58/out/phases.csv") if r["version"]=="stock"]
budget = read(OUT / "budget.csv")
nodes = read(OUT / "nodes.csv")


def speed(build, case, phase, timer):
    if build=="stock" and case=="legacy":
        field = "active_tps" if timer=="busy" else "wall_tps"
        return median(float(r[field]) for r in old if r["phase"]==("decode" if phase=="generation" else phase))
    return float(phases[build,case,phase][timer+"_tps"])


def f(x, digits=2):
    return f"{x:.{digits}f}".replace(".",",")


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---|"+"---:|"*(len(header)-1))
    for row in rows:
        assert len(row)==len(header)
        print("| " + " | ".join(row) + " |")
    print()


def comparisons(case, clock):
    builds = ["stock", "leader", "leader_trace"]
    if case=="code":
        builds.insert(1,"stock_trace")
    for build in builds:
        label = NAMES[build.split("_")[0]]
        if build.endswith("_trace"):
            label += " с таймерами"
        if case=="legacy" and build=="stock":
            label += " V58, архив"
        row = [label]
        for phase in PHASES:
            t = speed(build,case,phase,clock)
            ratio = t/speed("stock",case,phase,clock)
            delta = 100*(t/speed("leader",case,phase,clock)-1)
            row.extend([f(t,3),f(ratio)+"×",f(delta)+"%"])
        yield row


def probe_rows():
    for name in NAMES:
        for case in cases(name):
            for phase,title in PHASES.items():
                a,b = (phases[build,case,phase] for build in (name,name+"_trace"))
                def cost(k):
                    return f(100*(float(b[k])/float(a[k])-1))+"%"
                yield [NAMES[name]+" · "+case,title,cost("busy_s"),cost("wall_s"),
                       a["steal_s"],b["steal_s"],a["majflt"],b["majflt"]]


def parts(build, case):
    runs = [r for r in nodes if (r["build"],r["case"])==(build,case)]
    pre = [r for r in runs if int(r["pos"])<8]
    blocks = [(f"Вход {i+1}",[r]) for i,r in enumerate(pre)]
    gen = [r for r in runs if int(r["pos"])>=8]
    blocks += [(f"Шаги {j+1}–{j+4}",gen[j:j+4]) for j in range(0,16,4)]
    for label, rows in blocks:
        def total(key):
            return sum(int(r[key]) for r in rows)
        t = total("wall_ns")
        yield [label, f(t/1e6/len(rows)), *[f(100*total(k)/t) for k in ("gate_up","down","qkv","ssm","vocab","outside")]]


print("# Профиль V71 + V42 и Prism на полной сети\n")
print("Один поток EPYC 9V74. Скорости в токенах/с. Данные профилировщика служат диагностикой. "
      "Каждая сборка прошла каждый указанный вход один раз. Накладные расходы и дрейф не разделены. "
      "[Методика, ограничения и команды](README.md)\n")
for case,title in (("legacy","V58 · 1000 токенов"),("code","Код · 64 токена")):
    print("## "+title+"\n")
    for clock,heading in (("busy","Занятый CPU"),("wall","Реальное время")):
        print("### "+heading+"\n")
        table(["Вариант","Prefill","× Prism","Δ V71","Generation","× Prism","Δ V42"],comparisons(case,clock))
print("## Изменение длительности при включении профиля\n")
print("Положительная разница соответствует замедлению. Steal дан в секундах. Сопоставляются два самостоятельных запуска.\n")
table(["Сборка","Фаза","Δ CPU","Δ времени","Steal выкл.","Steal вкл.","Major выкл.","Major вкл."],probe_rows())
for name in NAMES:
    build = name+"_trace"
    for case in cases(build):
        print(f"## {NAMES[name]} · {case}\n")
        print("Доли в процентах реального времени. Для блоков по четыре шага время приведено на один шаг.\n")
        table(["Часть","мс","Gate + up","Down","QKV","SSM","Словарь","Остаток"],parts(build,case))
        for phase,title in PHASES.items():
            print(f"### {title}\n")
            rows = [r for r in budget if (r["build"],r["case"],r["phase"])==(build,case,phase)]
            assert set(r["group"] for r in rows)==set(GROUPS)
            table(["Группа","Доля, %","При 2×","Предел","Экономия при 2×, мс/вызов"],(
                [GROUPS[r["group"]],f(float(r["pct"]),3),f(float(r["speedup_2x"]),4),
                 f(float(r["limit"]),4),f(float(r["saved_ms_per_call_2x"]),3)] for r in rows))
