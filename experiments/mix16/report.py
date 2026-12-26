"""Generate the comparison, seconds saved and deployment budgets from verified samples."""
from statistics import median

from audit import ARMS, BUDGETS, CLOCKS, FRESH, MIB, MODES, OUT, ROOT, SCENARIOS, read

LABEL={"stock":"Prism","ref":"V71 + V42","C":"C · V80","A":"A · V57","B":"B · V42","AB":"AB · смесь"}
SOURCE={"riverbank":"Маяк","sensors":"Барометр","legacy":"V58"}
CLOCK={"busy":"Занятый CPU","wall":"Реальное время","thread":"Время потока"}
PHASE={"prefill":"P","generation":"G","total":"P + G"}
TIMES=read(OUT/"phases.csv")
MEM=read(OUT/"memory.csv")
QUALITY=read(OUT/"quality.csv")
EFFECTS=read(OUT/"interactions.csv")
LIMIT=read(OUT/"budgets.csv")
BORDER=read(OUT/"frontier.csv")
MICRO=read(OUT/"probe_ms.csv")


def f(n,dec=3,sign=False):
    return format(float(n),("+" if sign else "")+f".{dec}f").replace("-", "−").replace(".",",")


def table(header,rows):
    print("| "+" | ".join(header)+" |")
    print("|"+"|".join(["---"]+["---:"]*(len(header)-1))+"|")
    for row in rows:
        assert len(row)==len(header)
        print("| "+" | ".join(map(str,row))+" |")
    print()


def span(values,dec=3,sign=False):
    center=f(median(values),dec,sign)
    if len(values)==1:
        return center
    return f"{center} [{f(min(values),dec)} … {f(max(values),dec)}]"


def series(k,m,phase,c):
    return [float(r[c+"_tps"]) for r in TIMES if (r["mode"],r["source"],r["phase"])==(m,k,phase)]


def values(k,m,phase,c):
    v=series(k,m,phase,c)
    speed=median(v)
    prism=median(series(k,"stock",phase,c))
    ref=median(series(k,"ref",phase,c))
    return [span(v),f(speed/prism,2),f(100*(speed/ref-1),2,True)+"%"]


def performance(k):
    print("## "+SOURCE[k]+(" · 1000 + 16" if k=="legacy" else " · 16 входных токенов")+"\n")
    if k=="legacy":
        print("Один полный проход на путь. Все три контроля по времени ниже относятся к этой серии. "
              "C — внутригрупповая база, V71 + V42 — действующий лидер, Prism — исходная модель.\n")
    else:
        print("В каждой ячейке четыре прохода на одном тексте. У Prism по два в начале и конце серии, у V71 + V42 по одному в начале и конце. "
              "Первые четыре шага входят в 24. У двух длин общий prefill в каждом проходе.\n")
    for c in CLOCKS:
        print("### "+CLOCK[c]+"\n")
        header=["Режим","Prefill","× Prism","Δ V71"]
        phases=["P"]
        for n in ((16,) if k=="legacy" else (4,24)):
            header.extend([f"Generation {n}","× Prism","Δ V42"])
            phases.append(f"G{n}")
        rows=[[LABEL[m]]+[x for p in phases for x in values(k,m,p,c)] for m in MODES]
        if k=="legacy":
            table(header,rows)
        else:
            table(header[:4],[row[:4] for row in rows])
            table([header[0],*header[4:]],[[row[0],*row[4:]] for row in rows])


def pressure():
    print("## Размещение и память процесса\n")
    print("Данные — полезные байты 401 проекции, включая словари. Резерв — интервалы GGML для них. "
          "У путей с переупаковкой часть резерва хранится во временном файле. "
          "Для Prism исходные проекции доступны непосредственно в GGUF. В столбцах загрузки и исполнения "
          "указаны максимумы по процессам. Для работы учитывается также пик при освобождении модели. «После вызовов» — максимум снимков RSS без прогрева. Последний столбец — разброс общих пиков. Все размеры в МиБ.\n")
    rows=[]
    for m in MODES:
        items=[r for r in MEM if r["mode"]==m]
        peaks=[int(r["peak_kib"])/1024 for r in items]
        rows.append([LABEL[m],len(items),*[f(int(items[0][k])/MIB,2) for k in ("payload","reserved")],
                    *[f(max(int(r[k]) for r in items)/1024,2) for k in ("load_kib","run_kib","sampled_kib")],
                    span(peaks,2)])
    table(["Режим","Процессов","Данные","Резерв","Загрузка","Работа","После вызовов","Пик процесса"],rows)
    print("Число больших страничных ошибок процесса за вызовы сети и время steal логического процессора. "
          "Для каждого текста приведена медиана суммы обеих фаз при полном ответе, без прогрева. "
          "Ошибки не равны числу операций диска. Время steal уже отражено в реальном времени.\n")
    rows=[]
    for m in MODES:
        row=[LABEL[m]]
        for k in ("legacy",*FRESH):
            group=[r for r in TIMES if r["mode"]==m and r["source"]==k and r["phase"]!="G4"]
            for field in ("majflt","steal"):
                sums=[sum(float(x[field]) for x in group if x["rep"]==j) for j in sorted({x["rep"] for x in group})]
                row.append(f(median(sums),1 if field=="majflt" else 2))
        rows.append(row)
    table(["Режим"]+[SOURCE[k]+suffix for k in ("legacy",*FRESH) for suffix in (" · ошибки"," · steal, с")],rows)


def history():
    print("## Сопоставимость V58\n")
    print("Ранее — [серия №12](../storage/out/phases.csv) без mmap и "
          "[исторический внешний контроль](../v58/out/phases.csv). Для нового опыта изменён способ размещения. "
          "Здесь показана разница условий. В коэффициентах выше участвуют только свежие времена.\n")
    hist=read(ROOT/"storage/out/phases.csv")
    orig=[x for x in read(ROOT/"v58/out/phases.csv") if x["version"]=="stock"]
    rows=[]
    for c in CLOCKS:
        for m,tag in (("stock",None),("ref","leader"),("C","dict"),("AB","hybrid")):
            row=[CLOCK[c],LABEL[m]]
            for phase,short in (("prefill","P"),("generation","G16")):
                if tag:
                    prev=next(float(r[c+"_tps"]) for r in hist if r["mode"]==tag
                              and r["case"]=="legacy" and r["phase"]==phase)
                else:
                    prev=median(float(r["active_tps" if c=="busy" else "wall_tps"]) for r in orig
                                if r["phase"]==("decode" if phase=="generation" else phase))
                cur=median(series("legacy",m,short,c))
                row.extend([f(prev),f(cur),f(100*(cur/prev-1),2,True)+"%"])
            rows.append(row)
    table(["Часы","Режим","P ранее","P сейчас","Δ P","G ранее","G сейчас","Δ G"],rows)


def bracket():
    print("## Изменчивость контролей\n")
    print("Prism измерена дважды на каждом тексте перед факторной серией и ещё дважды после неё. "
          "У V71 + V42 по одному измерению до и после. В таблицах новых источников используем "
          "медианы всех четырёх и двух скоростей соответственно. Изменение скорости Prism "
          "влияет на оценку кратности ускорения. На взаимодействия внутри раунда эти контроли не влияют. "
          "Majflt — общее число больших страничных ошибок за все G24 данной строки.\n")
    for clock in CLOCKS:
        print("### "+CLOCK[clock]+"\n")
        rows=[]
        for k in FRESH:
            for label,title in (("stock","До"),("stockend","После"),("ref0","До"),("ref1","После")):
                group=[r for r in TIMES if r["label"]==label and r["source"]==k]
                row=[SOURCE[k],LABEL[group[0]["mode"]],title]
                for phase in ("P","G4","G24"):
                    row.append(f(median(float(r[clock+"_tps"]) for r in group if r["phase"]==phase)))
                row.append(sum(int(float(r["majflt"])) for r in group if r["phase"]=="G24"))
                rows.append(row)
        table(["Вход","Контроль","Порядок","P","G4","G24","Majflt"],rows)


def effects():
    print("## Как изменения влияют друг на друга\n")
    print("Все значения в секундах. Сначала считаем изменения внутри одного раунда. "
          "Ожидаемая экономия — сумма двух отдельных выигрышей относительно C. "
          "Фактическая — разность времён C и AB. Взаимодействие I положительно при дополнительной "
          "экономии. Для каждой величины приведена собственная медиана, поэтому разность медиан "
          "может отличаться от медианы разностей. Столбцы «A после B» и «B после A» дают вклад каждой замены в присутствии другой. Указано число раундов с I > 0. "
          "P — prefill, G — generation. [Все контрасты](out/interactions.csv).\n")
    for c in CLOCKS:
        print("### "+CLOCK[c]+"\n")
        rows=[]
        for k in ("legacy",*FRESH):
            for phase,n in ([("prefill",0)]+[(p,n) for n in ((16,) if k=="legacy" else (4,24))
                                           for p in ("generation","total")]):
                group=[r for r in EFFECTS if (r["source"],r["phase"],int(r["length"]),r["clock"])==(k,phase,n,c)]
                vals=[float(r["interaction"]) for r in group]
                rows.append([SOURCE[k],PHASE[phase]+(f" {n}" if n else ""),
                    *[f(median(float(r[t]) for r in group),3,True) for t in ("a","b","expected","joint","a_after_b","b_after_a")],
                    span(vals,3,True),f"{sum(v>0 for v in vals)}/{len(vals)}"])
        table(["Источник","Фаза","A","B","Ожидание","Факт AB","A после B","B после A","I","I > 0"],rows)


def probes():
    print("## От восьми матриц к сети\n")
    print("Время в мс на один обход, восемь раундов. В отдельном измерении суммируются времена "
          "каждой матрицы при нужном формате. Его взаимодействие нулевое по построению. "
          "В двух остальных измерены два обхода и длительность делится пополам. "
          "В блоках последнего слоя и выходной матрице всегда одна позиция. "
          "Время потока — CLOCK_THREAD_CPUTIME_ID. Прямое сравнение с сетью возможно по часам. "
          "[Замеры](out/probe.log) · [Расчёт](out/probe_ms.csv).\n")
    rows=[]
    for c in ("thread","wall"):
        for n in (1,16):
            for method,title in (("isolated","Раздельно"),("adjacent","Подряд"),("alternating","Чередование")):
                g=[r for r in MICRO if (int(r["width"]),r["clock"],r["method"])==(n,c,method)]
                rows.append([CLOCK[c],n,title,*[f(median(float(r[t]) for r in g),2) for t in (*ARMS,"expected","joint")],
                             span([float(r["interaction"]) for r in g],2,True)])
    table(["Часы","N","Порядок","C","A","B","AB","Ожидание","Факт AB","I"],rows)


def policies():
    print("## Парето и выбор по бюджету\n")
    print("Минимизируем медиану времени prefill, медиану времени генерации и максимальный пик RSS "
          "во всех измеренных процессах пути. Отбираем решения с полным совпадением выходов с V71 + V42. "
          "У Prism своя арифметика, её показатели точности указаны отдельно. "
          "В ячейке бюджета — режим с минимальной медианой суммы двух фаз и время в секундах. "
          "Прочерк означает, что измеренный пик превысил лимит у всех. "
          "Бюджет применяется к измерениям постфактум. Не задавали cgroup и не ограничивали файловый кеш. "
          "[Все точки](out/frontier.csv) · [Решения](out/budgets.csv).\n")
    table(["Путь","Максимум RSS, МиБ","Максимум после вызовов, МиБ","Весь процесс от, МиБ"],
          [[LABEL[m],f(max(int(r["peak_kib"]) for r in MEM if r["mode"]==m)/1024,2),
            f(max(int(r["sampled_kib"]) for r in MEM if r["mode"]==m)/1024,2),
            (max(int(r["peak_kib"]) for r in MEM if r["mode"]==m)+1023)//1024] for m in MODES])
    for c in ("wall","busy"):
        print("### "+CLOCK[c]+"\n")
        rows=[]
        for k,n in SCENARIOS:
            def match(r):
                return (r["source"],int(r["length"]),r["clock"])==(k,n,c)
            frontier=", ".join(r["mode"] for r in BORDER if match(r) and r["front_exact"]=="1")
            row=[f"{SOURCE[k]} + {n}",frontier]
            for r in LIMIT:
                if match(r):
                    row.append(r["mode"]+" · "+f(r["seconds"],2) if r["mode"] else "—")
            rows.append(row)
        table(["Запрос","Парето",*map(str,BUDGETS)],rows)


def checks():
    print("## Проверка выходов\n")
    print("Здесь приведены числа совпавших argmax и полных векторов относительно пути V71 + V42, "
          "включая по одному вектору с конца каждой порции prefill. "
          "Четыре первых шага не удваиваются. Это свободная жадная генерация. "
          "При расхождении предыдущих токенов следующие входы могут различаться.\n")
    rows=[]
    for m in MODES:
        row=[LABEL[m]]
        for k in ("legacy",*FRESH):
            q=next(r for r in QUALITY if r["mode"]==m and r["source"]==k)
            row.extend([q[t]+"/"+q["steps"] for t in ("top_equal","bit_equal")])
        rows.append(row)
    table(["Режим"]+[SOURCE[k]+suffix for k in ("legacy",*FRESH) for suffix in (" · top"," · логиты")],rows)


if __name__=="__main__":
    print("# Сочетания V57 и V42 на базе V80\n")
    print("[Решение и методика](README.md) · [Протокол](PROTOCOL.md) · [Замеры фаз](out/phases.csv) · [Память](out/memory.csv)\n")
    print("C — V80. A меняет gate/up, B — хвост сети, AB включает оба изменения. "
          "ref — лидер V71 + V42. Скорости в токенах/с, в скобках минимум и максимум. "
          "Коэффициенты рассчитаны по медианам скоростей до округления.\n")
    performance("legacy")
    history()
    bracket()
    for source in FRESH:
        performance(source)
    effects()
    probes()
    pressure()
    policies()
    checks()
