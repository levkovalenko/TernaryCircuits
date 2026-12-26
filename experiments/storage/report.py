"""Generate Russian tables from the archived timing, resident set and logits checks."""
from audit import CASES, CLOCKS, diagnostic, MIB, MODES, OUT, PHASES, ROOT, compare, read
from statistics import median

NAMES={"leader":"V71 + V42","dict":"V80","owned":"V80 отдельно","pair":"V57",
       "hybrid":"Смесь","cache":"Кеш","stock":"Prism"}
CASETITLE={"legacy":"V58 · 1000 + 16","cold":"Первый запрос · 16 + 4",
           "short":"Повторный короткий · 16 + 4","long":"Повторный длинный · 32 + 40",
           "odd":"Проверка переноса · 23 + 11"}
TIMES=read(OUT/"phases.csv")
MEM={r["mode"]:r for r in read(OUT/"memory.csv")}
FRONT=read(OUT/"frontier.csv")
PRISM=[r for r in read(ROOT/"v58/out/phases.csv") if r["version"]=="stock"]
HIST=[r for r in read(ROOT/"ffn_flow/out/phases.csv") if r["name"].startswith("ref")]


def f(number,n=2,sign=False):
    return format(float(number),("+" if sign else "")+f",.{n}f").replace(","," ").replace(".",",")


def table(header,rows):
    print("| "+" | ".join(header)+" |")
    print("|"+"|".join(["---"]+["---:"]*(len(header)-1))+"|")
    for row in rows:
        assert len(row)==len(header)
        print("| "+" | ".join(map(str,row))+" |")
    print()


def speeds(case,mode,phase,clock):
    if mode=="stock" and case=="legacy":
        field="active_tps" if clock=="busy" else "wall_tps"
        return [float(r[field]) for r in PRISM if r["phase"]==("decode" if phase=="generation" else phase)]
    return [float(r[clock+"_tps"]) for r in TIMES
            if (r["mode"],r["case"],r["phase"])==(mode,case,phase)]


def speed_table(case,clock):
    print("### "+("По занятому CPU" if clock=="busy" else "По реальному времени")+"\n")
    rows=[]
    for mode in ("stock",*MODES[:-1]):
        row=[NAMES[mode]+(" V58" if mode=="stock" and case=="legacy" else "")]
        for phase in PHASES:
            v=speeds(case,mode,phase,clock)
            t=median(v)
            stock=median(speeds(case,"stock",phase,clock))
            leader=median(speeds(case,"leader",phase,clock))
            row.extend([f(t,3)+(f" [{f(min(v),3)}–{f(max(v),3)}]" if len(v)>1 else ""),
                        f(t/stock),f(100*(t/leader-1),2,True)+"%"])
        rows.append(row)
    table(["Режим","Prefill","× Prism","Δ V71","Generation","× Prism","Δ V42"],rows)


def performance():
    print("# Скорость и бюджет памяти на полной сети\n")
    print("[Условия, выводы и воспроизведение](README.md) · [Время фаз](out/phases.csv) · "
          "[Память](out/memory.csv) · [Граница Парето](out/frontier.csv) · [Логиты](out/checks.csv)\n")
    print("Скорости в токенах/с. В скобках минимум и максимум, если было несколько запусков. "
          "Коэффициенты рассчитаны по медианам скоростей до округления. "
          "База для обеих дельт — текущая V71 + V42. В каждой фазе использованы одни и те же часы. "
          "Загрузка и инициализация учтены отдельно. Преобразования внутри decode входят во время вызова.\n")
    print("## "+CASETITLE["legacy"]+"\n")
    print("Текущая серия — один проход на вариант. Штатная Prism — [историческая серия V58]"
          "(../v58/out/phases.csv), один общий prefill и пять продолжений.\n")
    for clock in CLOCKS:
        speed_table("legacy",clock)
    print("### Дрейф контроля\n")
    print("Два [прошлых прохода](../ffn_flow/out/phases.csv) без PACK и один текущий на V58.\n")
    rows=[]
    for clock in CLOCKS:
        for phase in PHASES:
            old=[float(r[clock+"_tps"]) for r in HIST if r["phase"]==phase]
            cur=speeds("legacy","leader",phase,clock)[0]
            rows.append(["CPU" if clock=="busy" else "Часы",phase,f(median(old),3),
                         f(min(old),3)+"–"+f(max(old),3),f(cur,3),f(100*(cur/median(old)-1),2,True)+"%"])
    table(["Часы","Фаза","Ранее","Разброс","Сейчас","Δ"],rows)
    print("Влияние виртуализации и страничных ошибок на V58. Steal дан в секундах. "
          "Паузы остаются в реальном времени.\n")
    table(["Режим","Steal P","Steal G","Majflt P","Majflt G"],
          [[NAMES[m]]+[f(r[k],2 if k=="steal" else 0) for k in ("steal","majflt")
                      for r in TIMES if r["case"]=="legacy" and r["mode"]==m] for m in MODES[:-1]])


def recheck():
    data=read(OUT/"repeat_phases.csv")
    print("## Повторное сравнение V57 и V42 на V58\n")
    solo=diagnostic()
    print(f"В архивной дополнительной серии без mmap у V57 из одного снимка получено {f(median(solo),3)} "
          f"токена/с по часам [{f(min(solo),3)}–{f(max(solo),3)}]. "
          "У V71 + V42 все три попытки завершились после прогрева из-за нехватки памяти. "
          "Этот непарный результат не входит в дельты.\n")
    counts=[sum(r["phase"]=="generation" and r["mode"]==m for r in data) for m in ("leader","pair")]
    n=min(counts)
    print("Во второй серии использован mmap. До пяти продолжений после одного prefill на режим. "
          "Отношение к Prism здесь недоступно из-за другого режима загрузки. "
          "Все сохранённые [векторы](out/repeat_checks.csv) совпали с архивом. "
          "[Полные фазы](out/repeat_phases.csv) · [Диагностика](out/diagnostics).\n")
    print(f"Полных повторов у V71 + V42 — {counts[0]}, у V57 — {counts[1]}. "
          "Незавершённые ответы исключены из времени.\n")
    if n==0:
        print("Парное сравнение с mmap недоступно из-за нехватки памяти. "
              "Ниже приведена только диагностика завершённых фаз.\n")
        rows=[]
        for m in ("leader","pair"):
            for phase in PHASES:
                items=[r for r in data if r["mode"]==m and r["phase"]==phase]
                if not items:
                    continue
                rows.append([NAMES[m],phase,len(items),*[f(median(float(r[c+"_tps"]) for r in items),3)
                            for c in CLOCKS],sum(int(float(r["majflt"])) for r in items)])
        table(["Режим","Фаза","Число проходов","CPU, ток/с","Часы, ток/с","Всего majflt"],rows)
        return
    print(f"Для каждой версии взяты первые {n} полных продолжений. Дельты рассчитаны к V71 + V42 этой же пары.\n")
    data=[r for r in data if int(r["run"])<n]
    for clock in CLOCKS:
        def values(m,p):
            return [float(r[clock+"_tps"]) for r in data if r["mode"]==m and r["phase"]==p]
        rows=[]
        for m in ("leader","pair"):
            row=[NAMES[m]]
            for p in PHASES:
                v=values(m,p)
                t=median(v)
                row.extend([f(t,3)+(f" [{f(min(v),3)}–{f(max(v),3)}]" if len(v)>1 else ""),
                            f(100*(t/median(values("leader",p))-1),2,True)+"%"])
            for phase in PHASES:
                row.append(sum(int(float(r["majflt"])) for r in data if r["mode"]==m and r["phase"]==phase))
            rows.append(row)
        table(["Занятый CPU" if clock=="busy" else "Часы","Prefill","Δ V71","Generation","Δ V42",
               "Majflt P",f"Majflt G × {n}"],rows)
    print("Majflt — число больших страничных ошибок процесса. В колонке G сумма по продолжениям, включённым в сравнение. "
          "Этот счётчик отражает события подкачки страниц из хранилища. Он не измеряет байты трафика. "
          "Файловый кеш и свободная память не контролировались. Результат с mmap характеризует эту нагрузку, "
          "изолировать скорость декодера по нему нельзя.\n")



def mb(m,k):
    return f(int(MEM[m][k])/MIB)


def memory():
    print("## Размещение весов и память процесса\n")
    print("Один исходный файл GGUF размером 5 993 834 848 байт. "
          "401 проекция в нём занимает 5 599 641 600 байт. На диске новых копий весов нет. "
          "Все размеры ниже в МиБ. Словари и заголовки уже входят в данные. "
          "Резидентные страницы по mincore учитываются в объединении интервалов проекций при загрузке. "
          "Для отдельной V80 к ним добавлены непересекающиеся страницы отдельных блоков.\n")
    rows=[]
    for m in MODES:
        r=MEM[m]
        rows.append([NAMES[m],"/".join(r[k] for k in ("v42","v57","v80")) if m!="stock" else "—",
                     *[mb(m,k) for k in ("payload","dict_bytes","ggml","resident_ggml","side_resident",
                                         "projection_resident","page_over_payload","cache_peak")]])
    table(["Режим","42/57/80","Данные","Словари","Резерв GGML","В RAM GGML","Отдельно в RAM",
           "Всего в RAM при загрузке","Сверх данных","Пик кеша"],rows)
    print("Замеры процесса по /proc. Пик загрузки зафиксирован до инициализации контекста. "
          "После проверки проекций счётчик VmHWM сброшен. Пик работы включает контекст и весь набор запросов "
          "до отдельного теста вытеснения. У Prism набор короче, без V58. Буферы входят в RSS.\n")
    table(["Режим","VmSize загрузки","RSS загрузки","PSS загрузки","Пик загрузки","Пик работы","PSS в конце","RSS после free"],
          [[NAMES[m]]+[f(int(MEM[m][k])/1024) for k in ("load_vm_kib","load_rss_kib","load_pss_kib",
              "load_peak_kib","run_peak_kib","end_pss_kib","freed_rss_kib")] for m in MODES])
    b=read(OUT/"buffers_mib.csv")
    print("Резервы из [журнала GGML](out/buffers_mib.csv), округлённые движком.\n")
    table(["Режим","CPU модели","CPU REPACK","Выход","KV","Рекуррентный","Вычисления"],
          [[NAMES[r["mode"]]]+[f(r[k]) for k in list(r)[1:]] for r in b])
    print("### Запуск и стоимость преобразований\n")
    print("Секунды по часам. Cold — загрузка + создание контекста + первый prefill + 4 шага. "
          "Упаковка входит в загрузку. Последняя колонка измеряет callback освобождения буфера "
          "вместе с исходным обработчиком. Для немодифицированных библиотек внутренние таймеры отсутствуют.\n")
    rows=[]
    for m,r in MEM.items():
        first=next(x for x in FRONT if x["mode"]==m and x["case"]=="cold")
        rows.append([NAMES[m],f(r["load_s"],3),f(int(r["pack_ns"])/1e9,3) if r["pack_ns"] else "—",
                     f(r["init_s"],3),f(first["first_s"],3),
                     f(float(first["first_s"])+float(first["generation_s"]),3),
                     f(int(r["release_ns"])/1e9,3) if r["release_ns"] else "—"])
    table(["Режим","Загрузка","В т. ч. упаковка","Контекст","До конца prefill","Cold","Освобождение"],rows)
    c=MEM["cache"]
    ms=lambda k:f(int(c[k])/1e6,3)
    print(f"При лимите 416 МиБ четыре проекции заняли {mb('cache','cache_peak')} МиБ. "
          f"За серию, включая прогрев, {c['cache_hits']} попаданий, {c['cache_misses']} промаха. "
          f"Первичное заполнение заняло {ms('fill_ns')} мс. "
          "В основной серии вытеснений не было. После таймеров временно уменьшили бюджет до 64 МиБ. "
          f"Осталось {mb('cache','pressure_low')} МиБ, вытеснено {c['evictions']} из 4. "
          f"На снятие отображений ушло {ms('evict_ns')} мс. Вместе с повторной распаковкой "
          f"пауза составила {ms('pressure_ns')} мс. Инвалидация при освобождении заняла {ms('invalidate_ns')} мс "
          "и входит в стоимость обработчика. [Журнал кеша](out/cache.log).\n")


def pareto():
    print("## Бюджет и граница Парето\n")
    print("Меньше лучше по каждой из трёх координат. Первая — время prefill, для холодного старта "
          "с загрузкой и контекстом. Вторая — время генерации. Третья — максимум VmHWM с момента "
          "инициализации до конца данного режима в последовательности, для холодного старта также учтён "
          "пик загрузки. У повторных запросов показаны медианы длительностей, у памяти максимум. "
          "Порог в МиБ округлён вверх до целого. Доминирование проверяется до округления. "
          "Фронт всех текущих измерений и внутренний фронт без Prism указаны отдельно. "
          "В строках V58 внешний контроль исторический, поэтому отсутствует на фронте.\n")
    for case in CASES:
        group=[r for r in FRONT if r["case"]==case]
        print("### "+CASETITLE[case]+"\n")
        rows=[]
        for r in sorted(group,key=lambda r:int(r["peak_kib"])):
            rows.append([NAMES[r["mode"]],f(r["first_s"],3),f(r["generation_s"],3),
                         (int(r["peak_kib"])+1023)//1024,*(("да" if r[k]=="1" else "—")
                         for k in ("pareto_all","pareto_internal","vs_pair_leader"))])
        table(["Режим","До конца prefill, с","Generation, с","МиБ","Общий","Внутренний","Вне доминирования V57 и V42"],rows)
    print("Порог — наблюдение для данной очереди запросов. Малые разницы RSS или времени "
          "могут переставить соседние точки. Для каждого бюджета важна также сумма двух времён. "
          "В таблице ниже указан лучший внутренний вариант по этой сумме среди запустившихся "
          "в измеренном объёме. Это оценка по логам, ограничение через cgroup не применялось.\n")
    limits=(5900,6000,6040,6144,6400,6500)
    rows=[]
    for case in CASES:
        row=[CASETITLE[case]]
        for limit in limits:
            feasible=[r for r in FRONT if r["case"]==case and int(r["peak_kib"])<=limit*1024 and r["mode"]!="stock"]
            if not feasible:
                row.append("—")
            else:
                cost=lambda r:float(r["first_s"])+float(r["generation_s"])
                winner=min(feasible,key=cost)
                row.append(NAMES[winner["mode"]]+" · "+f(cost(winner)))
        rows.append(row)
    table(["Запрос"]+[str(limit)+" МиБ" for limit in limits],rows)


if __name__=="__main__":
    performance()
    recheck()
    memory()
    pareto()
    print("## Новые входы\n")
    top,exact=compare(read(OUT/"checks.csv"))
    print("Независимый запуск штатной Prism на тех же входах. В скобках указаны границы двух повторов "
          "на прогретых коротком и длинном запросах. Для первого запроса и контрольной длины выполнено "
          "по одному проходу. У 5 вариантов относительно V71 + V42 побитово совпали 665 из 665 векторов. "
          f"При сравнении с Prism на 58 уникальных шагах совпали выбранные токены в {top} случаях, "
          f"все байты логитов — в {exact}. "
          "Совпадение выбора токена не доказывает численного равенства.\n")
    for case in CASES[:-1]:
        print("## "+CASETITLE[case]+"\n")
        for clock in CLOCKS:
            speed_table(case,clock)
