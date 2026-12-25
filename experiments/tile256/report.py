"""Generate paired projection timing tables, including the split-rev4 ablation."""
from statistics import median
from analyze import HERE, LENGTHS, MODES, layout, read


def pretty(number):
    return f"{float(number):+.2f}%".replace(".",",")


print("# Сравнение ядер на проекциях Bonsai\n")
print("Время по часам. Знак плюс означает рост скорости. В каждой ячейке шесть парных раундов. "
      "Оба контроля режут вход после 128-го токена. Широкое ядро выполняет один проход.\n")
for label, name in (("Первые матрицы", "summary"), ("Другие слои", "late_summary")):
    rows = read(HERE / f"out/{name}.csv")
    print(f"## {label}\n")
    print("| Длина | Широкое к V71 | Мин … макс | Побед | Широкое к rev4 | Побед | rev4 к V71 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n in LENGTHS:
        group = {r["kernel"]:r for r in rows if int(r["n"])==n and r["matrix"]=="weighted397"}
        w = group["wide"]
        print(f"| {n} | {pretty(w['vs_v71'])} | {pretty(w['low'])} … {pretty(w['high'])} | "
              f"{w['wins']}/6 | {pretty(w['vs_rev4'])} | {w['wins_rev4']}/6 | {pretty(group['rev4']['vs_v71'])} |")
    print("\nЧисла выше получены из суммы времён с весами по частоте каждой формы. "
          "Ниже приведено изменение широкого ядра относительно раздельного rev4 по форме.\n")
    print("| Матрица | 129 | 232 | 256 |")
    print("|---|---:|---:|---:|")
    wide = [r for r in rows if r["matrix"]!="weighted397" and r["kernel"]=="wide"]
    for matrix in sorted({r["matrix"] for r in wide}):
        cells = [r for r in wide if r["matrix"]==matrix]
        assert [int(r["n"]) for r in cells]==list(LENGTHS)
        print("| "+matrix+" | "+" | ".join(pretty(r["vs_rev4"]) for r in cells)+" |")
    print()
print("## Чувствительность к отдельным медленным вызовам\n")
print("Дополнительный расчёт после просмотра разброса. Для каждой формы сначала берём медиану шести времён, "
      "затем суммируем с весами и сравниваем суммы. Ни один вызов не исключён.\n")
print("| Выборка | Длина | Широкое к V71 | Широкое к rev4 |")
print("|---|---:|---:|---:|")
weights = layout()[0]
for label, filename in (("Первые", "sweep"), ("Другие", "late")):
    raw = read(HERE / f"out/{filename}.csv")
    for n in LENGTHS:
        def cost(m,g,mode):
            return median(float(r["wall"]) for r in raw if
                          (int(r["rows"]),int(r["ng"]),int(r["n"]),r["kernel"]) == (m,g,n,mode))
        t = {mode:sum(count*cost(m,g,mode) for (m,g),count in weights.items()) for mode in MODES}
        print(f"| {label} | {n} | {pretty(100*(t['adaptive']/t['wide']-1))} | "
              f"{pretty(100*(t['rev4']/t['wide']-1))} |")
print()
print("В основных таблицах каждое отношение вычисляется внутри одного раунда, затем берётся медиана. "
      "Суммы по формам моделируют 397 проекций. [Условия эксперимента](README.md)")
