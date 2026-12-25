"""One quality observation per task. Never pool different prompts to estimate throughput."""
import argparse
import json
from math import sqrt
from statistics import median, mean
import numpy as np
from audit import audit, fixed, ident, read, success, write, ALL, TEST, OUT


def wilson(good, total):
    z = 1.959963984540054
    p = good/total
    base = 1 + z*z/total
    mid = (p+z*z/(2*total))/base
    d = z*sqrt((p*(1-p)+z*z/(4*total))/total)/base
    return max(0,mid-d), min(1,mid+d)


def boot(values):
    samples=np.random.default_rng(42083).choice(values,(20000,len(values)),replace=True)
    lo,hi=np.quantile(samples.mean(axis=1),[.025,.975])
    return float(lo),float(hi)


def mismatch(a,b):
    for j,(x,y) in enumerate(zip(a,b),1):
        if x!=y:
            return j
    return 0 if len(a)==len(b) else min(len(a),len(b))+1


def chain(series,key,arm):
    first=series[key,"prism" if arm=="prism" else "v42","prefill",0][-1]
    return [int(c["top"]) for c in [first,*series[key,arm,"free",0]]]


def quality(s):
    result={}
    for key,task in s.tasks.items():
        ref=chain(s.runs["test"],key,"v42")
        stock=chain(s.runs["stock"],key,"prism")
        control=fixed(s.runs["test"],key,"v42")
        for arm in ALL:
            series=s.runs["stock" if arm=="prism" else "test"]
            ids=chain(series,key,arm)
            text,done,correct=success(ids,s.pieces,task)
            calls=fixed(series,key,arm)
            rows=s.scores[key,arm]
            diff=[float(x["nll"])-float(y["nll"])
                  for x,y in zip(rows,s.scores[key,"v42"],strict=True)]
            top=[c["top"] for c in calls]
            top_ref=[c["top"] for c in control]
            exact=[s.signatures[ident(x)]==s.signatures[ident(y)] for x,y in zip(calls,control,strict=True)]
            result[key,arm]=dict(task=key,arm=arm,answer=text,eog=int(done),correct=int(correct),
                emitted=len(ids),first_free=mismatch(ref,ids),first_prism=mismatch(stock,ids),targets=len(top),
                exact=sum(exact),same_top=sum(x==y for x,y in zip(top,top_ref,strict=True)),
                first_fixed=mismatch(top,top_ref),gold_top=sum(int(x)==y for x,y in zip(top,task.gold,strict=True)),
                nll=mean(float(r["nll"]) for r in rows),delta=mean(diff),delta_text=mean(diff[:-1]),
                kl=mean(float(r["kl"]) for r in rows))
    return result


def duration(calls,clock):
    return sum(float(c[clock]) for c in calls)


def rates(s):
    results=[]
    for key in [*s.tasks,"legacy"]:
        for clock in ("busy","wall"):
            for arm in ALL:
                if key=="legacy" and arm=="prism":
                    original=[r for r in read("../v58/out/phases.csv") if r["version"]=="stock"]
                    for r in original:
                        results.append(dict(task=key,clock=clock,arm=arm,path=r["phase"],rep=int(r["run"]),
                            tokens=int(r["tokens"]),sec=float(r[clock]),tps=int(r["tokens"])/float(r[clock]),
                            majflt=int(r["majflt"])))
                    continue
                backend="legacy" if key=="legacy" else "stock" if arm=="prism" else "test"
                for (case,which,path,rep),rows in s.runs[backend].items():
                    if case!=key or (which!=arm and path!="prefill"):
                        continue
                    length=sum(int(c["count"]) for c in rows)
                    sec=duration(rows,clock)
                    results.append(dict(task=case,clock=clock,arm=arm,path="decode" if path=="reg" else path,
                        rep=rep,tokens=length,sec=sec,tps=length/sec if length else None,
                        majflt=sum(int(c["majflt"]) for c in rows)))
    return results


def subset(rates,key,clock,arm,path):
    return [r for r in rates if (r["task"],r["clock"],r["arm"],r["path"])==(key,clock,arm,path)]


def speeds(rates,key,clock,arm,path):
    return [row["tps"] for row in subset(rates,key,clock,arm,path)]


def comparison(s,rates):
    rows=[]
    for key in [*s.tasks,"legacy"]:
        for clock in ("busy","wall"):
            for path in ("prefill","decode" if key=="legacy" else "fixed"):
                base=speeds(rates,key,clock,"prism",path)
                ref=speeds(rates,key,clock,"v42",path)
                for arm in ALL:
                    xs=speeds(rates,key,clock,arm,path)
                    value=median(xs)
                    ratios=[] if arm=="prism" else [100*(x/y-1) for x,y in zip(xs,ref,strict=True)]
                    rows.append(dict(task=key,clock=clock,path=path,arm=arm,n=len(xs),
                        median=value,minimum=min(xs),maximum=max(xs),factor=value/median(base),
                        change=100*(value/median(ref)-1),pairs=len(ratios),
                        wins=sum(v>0 for v in ratios),paired_median=median(ratios) if ratios else "",
                        paired_min=min(ratios) if ratios else "",paired_max=max(ratios) if ratios else ""))
    return rows


def timing(s,rates,answers):
    times={}
    for key in s.tasks:
        for clock in ("busy","wall"):
            for arm in ALL:
                p=subset(rates,key,clock,arm,"prefill")
                g=subset(rates,key,clock,arm,"free")
                tt=[a["sec"]+b["sec"] for a,b in zip(p,g,strict=True)]
                assert all(a["rep"]==b["rep"] for a,b in zip(p,g,strict=True))
                times[key,arm,clock]=dict(task=key,clock=clock,arm=arm,
                    emitted=answers[key,arm]["emitted"],stop="eog" if answers[key,arm]["eog"] else "limit",
                    correct=answers[key,arm]["correct"],median_s=median(tt),min_s=min(tt),max_s=max(tt),
                    generation_s=median(row["sec"] for row in g))
    return times


def pack(rows):
    return [{k:f"{v:.10f}" if isinstance(v,float) else str(v) for k,v in row.items()} for row in rows]


def render(s,answers,comp,times):
    def v(x,places=3):
        return f"{x:.{places}f}".replace(".",",")
    def signed(x,places=2):
        return f"{x:+.{places}f}".replace(".",",")
    def value(r):
        return f'{v(r["median"])} · {v(r["factor"],2)}× · {signed(r["change"])}%'
    def dash(n):
        return str(n) if n else "—"
    def label(arm):
        return dict(prism="Prism",v42="V42",v79="V79 eighth",v83="V83")[arm]
    def delta_range(xs):
        a,b=boot(xs)
        return f"{signed(mean(xs),4)} [{signed(a,4)} … {signed(b,4)}]"
    def get(key,clock,arm,path):
        return next(r for r in comp if (r["task"],r["clock"],r["arm"],r["path"])==(key,clock,arm,path))
    def speed_table(keys,clock,path):
        print("###", "Занятый CPU" if clock=="busy" else "Реальное время")
        print()
        print("| Вход | Режим | Prefill | Диапазон | Generation | Диапазон | Победы над V42 |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for k in keys:
            for a in ALL:
                p=get(k,clock,a,"prefill")
                g=get(k,clock,a,path)
                def spread(r):
                    return "1 замер" if r["n"]==1 else f'{v(r["minimum"])} … {v(r["maximum"])}'
                w=f'{g["wins"]}/{g["pairs"]}' if a in ("v79","v83") else "—"
                print(f"| {k} | {label(a)} | {value(p)} | {spread(p)} | {value(g)} | {spread(g)} | {w} |")
        print()
    print("# Ответы, вероятности и скорость полной модели\n")
    print("[Условия, источники и ограничения](README.md) · [Вызовы и времена](out/rates.csv) · [Логиты на эталоне](out/scores.csv) · [Итоги по заданиям](out/answers.csv)\n")
    print("## Качество на восьми заданиях\n")
    print("Доля решений требует точного текста и завершения. Интервал Уилсона 95% ориентировочный. "
          "Разница NLL в натах на токен, ниже лучше. В скобках 95% интервал парного бутстрэпа по заданиям. "
          "Каждый запрос имеет одинаковый вес. Доля совпадений top-1 и логитов посчитана по позициям на эталонной истории. "
          "Длинная задача занимает 44 из 71 позиций.\n")
    print("| Режим | Решено | Интервал | До EOG | Весь ответ как у V42 | Top-1 как у V42 | Логиты как у V42 | Δ NLL к V42 | KL от V42 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ALL:
        a=[answers[key,arm] for key in s.tasks]
        total=sum(x["targets"] for x in a)
        ok=sum(x["correct"] for x in a)
        lo,hi=wilson(ok,len(a))
        eq=sum(x["first_free"]==0 and x["eog"] for x in a)
        print(f'| {label(arm)} | {ok}/{len(a)} | {v(100*lo,1)} … {v(100*hi,1)}% | '
              f'{sum(x["eog"] for x in a)}/{len(a)} | {eq}/{len(a)} | {sum(x["same_top"] for x in a)}/{total} | '
              f'{sum(x["exact"] for x in a)}/{total} | {delta_range([x["delta"] for x in a])} | '
              f'{v(mean(x["kl"] for x in a),5)} |')
    print("\n## Свободное продолжение\n")
    print("Номер первого различия с контролем отсчитывается от единицы, включая предсказание после prefill. "
          "Длительность в секундах до EOG или лимита равна медиане сумм prefill и generation по проходам. "
          "Загрузка модели, сериализация состояния, выбор максимума и запись результатов исключены. [Разброс](out/completion.csv).\n")
    print("| Задание | Режим | Выход | Токенов | Стоп | Решено | От V42 | От Prism | CPU, с | По часам, с |")
    print("|---|---|---|---:|---|---|---:|---:|---:|---:|")
    for key in s.tasks:
        for arm in ALL:
            a=answers[key,arm]
            text=json.dumps(a["answer"],ensure_ascii=False).replace("|","&#124;").replace("`","&#96;")
            ok="да" if a["correct"] else "нет"
            cpu,wall=[times[key,arm,clock] for clock in ("busy","wall")]
            print(f'| {key} | {label(arm)} | `{text}` | {a["emitted"]} | {wall["stop"]} | {ok} | '
                  f'{dash(a["first_free"])} | {dash(a["first_prism"])} | {v(cpu["median_s"])} | {v(wall["median_s"])} |')
    print("\n## Одинаковая эталонная история\n")
    print("Первая позиция получена из общего prefill у трёх внутренних вариантов. "
          "NLL и KL при температуре 1 усреднены по позициям конкретного задания. "
          "Отдельный столбец исключает конечный маркер из Δ NLL. Совпадение top-1 с эталоном проверяет жадный выбор на правильной истории.\n")
    print("| Задание | Режим | Top-1 верен | Top-1 как у V42 | Первое отличие | NLL | Δ NLL | Δ без EOG | KL |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in s.tasks:
        for arm in ALL:
            x=answers[key,arm]
            print(f'| {key} | {label(arm)} | {x["gold_top"]}/{x["targets"]} | {x["same_top"]}/{x["targets"]} | '
                  f'{dash(x["first_fixed"])} | {v(x["nll"],5)} | {signed(x["delta"],5)} | '
                  f'{signed(x["delta_text"],5)} | {v(x["kl"],5)} |')
    print("\n## 1000 токенов V58 и 16 жадных шагов\n")
    print("В ячейках указаны токены/с, отношение к Prism и изменение к V71 в prefill или V42 в generation. "
          "Для V79 и V83 используется тот же самый prefill V71. Приведены медианы скоростей и диапазоны "
          "от минимума до максимума. Проценты по медианам и парные разницы [сохранены отдельно](out/compare.csv).\n")
    print("Prism взята из [архива V58](../v58/out/phases.csv), один prefill и пять генераций. "
          "У внутренних версий первые 1536 МиБ упакованных весов размещены в файловой памяти. Отношение к архиву справочное. В текущей серии один prefill и два раунда генерации на версию. Каждая ветка выбирает собственное продолжение. "
          "Этот тест фиксирует число вызовов даже при ранней остановке и исключён из оценки качества.\n")
    for clock in ("busy","wall"):
        speed_table(["legacy"],clock,"decode")
    print("## 32 токена на входе и фиксированные правильные продолжения\n")
    print("Свежие измерения всех версий. У Prism один проход, у V71 два прохода, на каждый снимок V71 приходится "
          "по одной генерации каждого из трёх вариантов. Generation измерена на одном и том же эталонном продолжении, "
          "входом каждого вызова служит токен текста ответа. EOG в модель не подаётся. Короткие случаи содержат всего "
          "два–шесть вызовов и чувствительны к шуму. У series 43 вызова. Обозначения те же, что в таблицах V58.\n")
    for clock in ("busy","wall"):
        speed_table(s.tasks,clock,"fixed")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    args=cli.parse_args()
    study=audit()
    answers=quality(study)
    samples=rates(study)
    comp=comparison(study,samples)
    times=timing(study,samples,answers)
    for name,rows in [("rates",samples),("compare",comp),("answers",answers.values()),("completion",times.values())]:
        records=pack(rows)
        path=OUT/f"{name}.csv"
        if args.collect:
            write(path,records)
        assert read(path)==records
    render(study,answers,comp,times)
