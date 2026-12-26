"""Produce tables for the profile, keeping instrumented runs distinct."""
from statistics import median
from audit import HERE,OUT,read,BUILDS

PHASES=("prefill","generation")
LABELS={"stock_trace":"Prism с таймерами","leader":"V71 + V42","leader_trace":"V71 + V42 с таймерами",
        "stock":"Prism V58, архив","prior":"V71 + V42, архив"}
GROUPS={
    "gate_up":"FFN gate/up","down":"FFN down","qkv":"QKV","attn_gate":"Attention gate",
    "attn_out":"Attention out","vocab":"Словарь","q8":"Подготовка Q8","ssm":"SSM",
    "ssm_out":"SSM out","attention":"Attention","hadamard":"Адамар","rope":"RoPE",
    "data":"Копирование и перестановки","elementwise":"Поэлементные","swiglu":"SwiGLU",
    "norm":"Нормировки","backend_gap":"Внутри бэкенда вне узлов","scheduler":"Планировщик",
    "outside":"Вне планировщика",
}


def fmt(x,digits=3):
    return f"{x:.{digits}f}".replace(".",",")


def speeds(clock):
    metric = clock+"_tps"
    rates = {(r["build"],r["phase"]):float(r[metric]) for r in read(OUT/"phases.csv")}
    prior = read(HERE.parent/"node_profile/out/phases.csv")
    v58 = read(HERE.parent/"v58/out/phases.csv")
    for p in PHASES:
        rates["prior",p], = [float(r[metric]) for r in prior if r["build"]=="leader"
                             and r["case"]=="legacy" and r["phase"]==p]
        rates["stock",p] = median(float(r["active_tps" if clock=="busy" else "wall_tps"])
                                  for r in v58 if r["version"]=="stock" and
                                  r["phase"]==("decode" if p=="generation" else p))
    print("| Вариант | Prefill | × Prism V58 | Δ V71 | Generation | × Prism V58 | Δ V42 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in ("stock","prior",*BUILDS):
        row = [LABELS[name]]
        for p in PHASES:
            t = rates[name,p]
            row.extend([fmt(t),fmt(t/rates["stock",p],2)+"×",fmt(100*(t/rates["leader",p]-1),2)+"%"])
        print("| "+" | ".join(row)+" |")
    print()
    pair = [rates["leader_trace",p]/rates["stock_trace",p] for p in PHASES]
    overhead = [100*(rates["leader",p]/rates["leader_trace",p]-1) for p in PHASES]
    print(f"При включённых таймерах отношение скоростей V71 + V42 и Prism составило "
          f"{fmt(pair[0],2)}× и {fmt(pair[1],2)}×. У V71 + V42 время с таймерами относительно прохода без них "
          f"изменилось на {fmt(overhead[0],2)}% и {fmt(overhead[1],2)}%. Порядок фаз — prefill и generation.\n")


def report():
    print("# Профиль полной сети на входе V58\n")
    print("Скорости в токенах/с. Три новых прохода по 1000 + 16 токенов на CPU 2. "
          "У каждого варианта один проход. Архив V58 содержит общий prefill и медиану пяти генераций. "
          "Архив лидера взят из [node_profile](../node_profile). Коэффициенты к штатному Prism считаются "
          "по историческому V58 без таймеров. Дельты считаются по новому запуску лидера без таймеров. "
          "Сравнение двух новых диагностических сборок вынесено под каждую таблицу.\n")
    print("[Условия и ограничения](README.md) · [Скорости и RSS](out/phases.csv) · "
          "[Все вызовы](out/nodes.csv) · [Начало и конец генерации](out/budget.csv)\n")
    for title,clock in (("Занятый CPU","busy"),("Реальное время","wall")):
        print("## "+title+"\n")
        speeds(clock)
    print("## Где можно сэкономить время\n")
    print("Сортировка по экономии за один вызов при двукратном ускорении группы. "
          "Для prefill один вызов обрабатывает 128 или 104 токена, для generation один токен. "
          "Оценки предполагают неизменное время остальных групп. В строках с остатком "
          "экономия приведена только как верхняя оценка для соответствующей категории.\n")
    table = read(OUT/"budget.csv")
    for build in ("leader_trace","stock_trace"):
        for phase in PHASES:
            print("### "+LABELS[build]+" · "+phase+"\n")
            print("| Группа | Доля, % | мс/вызов | Экономия при 2×, мс/вызов | Ускорение фазы при 2× | Предел |")
            print("|---|---:|---:|---:|---:|---:|")
            for r in table:
                if r["build"]!=build or r["phase"]!=phase:
                    continue
                saved = float(r["saved_ms_per_call_2x"])
                print("| "+" | ".join([GROUPS[r["component"]],fmt(float(r["pct"]),5),
                      fmt(2*saved,4),fmt(saved,4),fmt(float(r["speedup_2x"]),6),fmt(float(r["limit"]),6)])+" |")
            print()


if __name__=="__main__":
    report()
