"""Render both clocks and both controls, plus paired unit timings and live arrays."""
from statistics import median

from account import OUT, PLANS, COUNTS, read
from audit import ROOT, ORDER, PHASES


def f(x,n=3):
    return f"{x:.{n}f}".replace(".",",")


def delta(x):
    return f(100*(x-1),2)+"%"


def network():
    records=read(OUT/"phases.csv")
    stock=read(ROOT/"v58/out/phases.csv")
    prior=read(ROOT/"scheduler/out/phases.csv")
    for clock,title in (("busy","Занятый CPU"),("wall","Реальное время")):
        print("### "+title+"\n")
        rates={}
        for phase in PHASES:
            key=clock+"_tps"
            rates["stock",phase]=median(float(r["active_tps" if clock=="busy" else "wall_tps"])
                for r in stock if r["version"]=="stock" and r["phase"]==("decode" if phase=="generation" else phase))
            rates["old",phase],=[float(r[key]) for r in prior if r["build"]=="leader" and r["phase"]==phase]
            for r in records:
                if r["phase"]==phase:
                    rates[r["name"],phase]=float(r[key])
            for mode in ("ref","pack"):
                rates[mode,phase]=median(rates[mode+i,phase] for i in ("1","2"))
        print("| Реализация | Prefill | × Prism | Δ V71 | Generation | × Prism | Δ V42 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for label,name in (("Prism V58, архив","stock"),("V71 + V42, прошлый проход","old"),
                          ("V71 + V42, контроль","ref"),("PACK","pack")):
            row=[label]
            for phase in PHASES:
                t=rates[name,phase]
                row.extend([f(t),f(t/rates["stock",phase],2)+"×",delta(t/rates["ref",phase])])
            print("| "+" | ".join(row)+" |")
        print()
        print("| Пара | Контроль prefill | PACK prefill | Δ | Контроль generation | PACK generation | Δ |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for i in ("1","2"):
            row=["Контроль → PACK" if i=="1" else "PACK → контроль"]
            for phase in PHASES:
                a,b=(rates[m+i,phase] for m in ("ref","pack"))
                row.extend([f(a),f(b),delta(b/a)])
            print("| "+" | ".join(row)+" |")
        print()
    print("### Память процесса и среда\n")
    print("| Запуск | Пик RSS, МиБ | Steal prefill, с | Steal generation, с | Большие страничные ошибки |")
    print("|---|---:|---:|---:|---:|")
    for name in ORDER:
        a,b=[r for r in records if r["name"]==name]
        assert a["rss_kib"]==b["rss_kib"]
        print(f"| {name} | {f(int(a['rss_kib'])/1024,2)} | {f(float(a['steal']),2)} | "
              f"{f(float(b['steal']),2)} | {int(float(a['majflt'])+float(b['majflt']))} |")
    print()


def unit():
    records=read(OUT/"unit.csv")
    print("## Один FFN в контексте модели\n")
    print("Для каждой формы измерены слои 0, 17 и 47 на отдельном входе. У каждого слоя восемь раундов. "
          "Время приведено в миллисекундах за вызов FFN. В колонке изменения стоит медиана парных отношений времени к FULL "
          "минус единица. Отрицательный знак означает сокращение времени. Медиана отношений может отличаться от отношения медиан.\n")
    for clock,title in (("wall","Реальное время"),("thread","Время потока")):
        print("### "+title+"\n")
        print("| Позиций | План | Медиана, мс | Мин. | Макс. | Δ времени | Побед из 24 |")
        print("|---:|---|---:|---:|---:|---:|---:|")
        for r in records:
            if r["layer"]!="all" or r["clock"]!=clock:
                continue
            row=[r["n"],r["plan"].upper(),*[f(float(r[k])) for k in ("median_ms","min_ms","max_ms")],
                 delta(float(r["median_relative_time"])),r["wins"] if r["plan"]!="full" else "—"]
            print("| "+" | ".join(row)+" |")
        print()


def memory():
    print("## Промежуточные массивы на один FFN\n")
    print("Расчёт по активным срезам, без входа, конечного выхода, весов, запаса ёмкости и диагностических копий. "
          "В последней колонке учтены дополнительные логические чтения и записи частичных сумм down по сравнению с FULL. "
          "Это оценка работы кода, не измерение трафика DRAM.\n")
    print("| Позиций | План | Пик, КиБ | Δ к FULL | Проходов по весам | Веса, МиБ | Доп. обмен down, МиБ |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    records=read(OUT/"memory.csv")
    for n in COUNTS:
        rows=[r for r in records if int(r["n"])==n]
        assert [r["plan"] for r in rows]==list(PLANS)
        for r in rows:
            peak=int(r["peak_bytes"])
            print(f"| {n} | {r['plan'].upper()} | {f(peak/1024,2)} | {delta(peak/int(rows[0]['peak_bytes']))} "
                  f"| {r['passes']} | {f(int(r['weight_reads'])/2**20,2)} | {f(int(r['extra_down_rw'])/2**20,2)} |")
    print()


if __name__=="__main__":
    print("# Передача активаций между проекциями FFN\n")
    print("[Решение и методика](README.md) · [Скорости всех проходов](out/phases.csv) · "
          "[Все 288 измерений FFN](out/probe.flow) · [Разбивка по слоям](out/unit.csv) · [Учёт памяти](out/memory.csv)\n")
    print("## Полная сеть на V58\n")
    print("Скорость в токенах/с, выше лучше. По два независимых прохода в порядке контроль, PACK, PACK, контроль. "
          "В основных строках приведены медианы двух скоростей каждой фазы. В соседних парах показаны оба повтора. "
          "Текущий контроль — V71 при prefill и V42 при generation. Исторический Prism V58 без модификаций "
          "использует один prefill и пять генераций с общим снимком. Архив лидера взят из предыдущей серии "
          "[scheduler](../scheduler/out/phases.csv) без таймеров. GLU и STREAM измерены только на FFN, их скорости полной сети неизвестны.\n")
    network()
    unit()
    memory()
