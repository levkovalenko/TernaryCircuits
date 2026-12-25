"""Generate both measurement tables and the next-experiment planning worksheet."""
from math import sqrt,expm1
from statistics import median
import argparse
from audit import out,root,read,compare,short,old,new
from stats_aa import by_prompt,estimate,components,pairs,required,minimum_gain

def fmt(x,n=3):
    return '—' if x is None else f'{x:.{n}f}'.replace('.',',')

def pct(delta):
    return '—' if delta is None else f'{100*delta:+.2f}%'.replace('.',',')

def tr(*items):
    print('| '+' | '.join(map(str,items))+' |')

def header(*items):
    print()
    tr(*items)
    tr('---',*(['---:']*(len(items)-1)))

def historical():
    hist=root.parent/'v84/out'
    source=read(hist/'stock-phases.csv')+read(hist/'original-phases.csv')
    source.extend(dict(r,case='legacy') for r in read(root.parent/'v58/out/phases.csv') if r['version']=='stock')
    return source

def compare_speed(phases,clock):
    source=historical()
    header('Вход','Prism P','A P','B P','B/Prism','B к A','Prism G','A G','B G','B/Prism','B к A')
    for key in old+new:
        values=[f'{key} · {64 if key in short else 1000}']
        for label in ('prefill','decode'):
            def speed(data,arm):
                xs=[float(r[clock+'_tps']) for r in data if r['case']==key and r['phase']==label
                    and r['version']==arm and r.get('suite')!='positive']
                return median(xs) if xs else None
            a,b,stock=speed(phases,'A'),speed(phases,'B'),speed(source,'stock')
            assert a and b and bool(stock)==(key in old)
            values.extend([fmt(stock),fmt(a),fmt(b),fmt(b/stock,2)+'×' if stock else '—',pct(b/a-1)])
        tr(*values)

def drift(phases):
    print("""
## Повторяемость между сериями

Медианы скорости того же лидера V71 + V42 на совпадающих входах V84. Здесь объединены все четыре запуска A и B каждого текста. Сравнение описательное, между сериями изменились порядок и окружение замеров. Число повторов исходного длинного prefill равно одному.""")
    ref=[r for label in ('mixed','long') for r in read(root.parent/f'v84/out/{label}-phases.csv')
         if r['version']=='v71']
    header('Вход','Часы','Prefill V84','Сейчас','Дрейф','Generation V84','Сейчас','Дрейф')
    for key in old:
        for clock in ('active','wall'):
            cols=[key,clock]
            for label in ('prefill','decode'):
                def rate(data):
                    return median(float(r[clock+'_tps']) for r in data if r['case']==key and r['phase']==label)
                prev,now=rate(ref),rate(phases)
                cols.extend([fmt(prev),fmt(now),pct(now/prev-1)])
            tr(*cols)
    print("""
## Системные счётчики

Все вызовы A/A без прогрева и двойной работы. В каждой группе указан диапазон суммарной доли steal по отдельным проходам фазы и суммы событий по всем проходам. Busy — разность счётчиков user + nice + system закреплённого процессора. В этот показатель может попадать посторонняя работа на том же процессоре. Доля steal делится на wall. Ожидание в очереди отдельно из занятого времени не вычитается.""")
    raw=read(out/'runs.csv')
    header('Длина','Фаза','Проходов','Steal / wall','Малые ошибки страниц','Крупные','Добровольные переключения','Принудительные')
    for n in ('64','1000'):
        for label in ('prefill','decode'):
            block=[r for r in phases if r['length']==n and r['suite']!='positive' and r['phase']==label]
            ids={r['run'] for r in block}
            calls=[r for r in raw if r['run'] in ids and (int(r['pos'])>=8)==(label=='decode')]
            steal=[float(r['steal'])/float(r['wall']) for r in block]
            tr(n,label,len(block),fmt(100*min(steal),1)+'–'+fmt(100*max(steal),1)+'%',
               *(sum(int(r[k]) for r in calls) for k in ('minflt','majflt','voluntary','involuntary')))


def report(collect):
    phases=read(out/'phases.csv')
    data=list(pairs(phases))
    assert len(data)==84
    compare('pairs.csv',data,collect)
    print('''# A/A · Насколько воспроизводимы измерения V71 + V42

**A и B исполняют один код.** Положительное изменение показывает, насколько B оказался быстрее A. Это оценка разброса измерений. Для положительного контроля B повторяет полную работу два раза на тот же полезный запрос. Этот режим приведён отдельно.

## Основная проверка

Внутри раунда считаем ln(t_A/t_B). Сначала усредняем логарифмы по раундам текста, затем по текстам одной длины. В таблице показаны изменения скорости в процентах после обратного преобразования, в скобках 95% интервалы Стьюдента по текстам. В строках с одним текстом интервал по источникам не определён. Указаны минимальное и максимальное изменения отдельных пар.''')
    tags={'cal':'Калибровка','test':'Проверка','pooled':'Все A/A','positive':'Двойная работа'}
    budgets=[]
    for clock,name in [('busy','Занятый CPU'),('wall','Реальное время')]:
        print('\n### '+name)
        header('Набор','Длина','Фаза','Текстов','Пар','Изменение (95% ДИ)','Мин … макс','Побед B')
        for tag in tags:
            for n in (64,1000):
                for phase in ('prefill','decode'):
                    selected=[r for r in data if r['clock']==clock and r['length']==n and r['phase']==phase
                              and (r['suite']==tag or (tag=='pooled' and r['suite']!='positive'))]
                    if not selected: continue
                    samples=by_prompt(selected)
                    gain,lo,hi=estimate(samples)
                    delta=[expm1(r['log_ratio']) for r in selected]
                    ci='—' if lo is None else f'{pct(lo-1)} … {pct(hi-1)}'
                    tr(tags[tag],n,phase,len(samples),len(selected),f'{pct(gain-1)} ({ci})',
                       f'{pct(min(delta))} … {pct(max(delta))}',sum(x>0 for x in delta))
                    if tag not in ('cal','pooled'): continue
                    between,within=components(samples)
                    for rounds in (2,4,8):
                        sigma=sqrt(between+within/rounds)
                        mde=minimum_gain(len(samples),sigma)
                        budgets.append(dict(dataset=tag,clock=clock,n=n,phase=phase,sources=len(samples),
                             within_sd=f'{sqrt(within):.7f}',between_sd=f'{sqrt(between):.7f}',
                             rounds=rounds,mde=f'{mde:.6f}' if mde else '',
                             **{f'prompts_{g}pct':required(sigma,g/100) for g in (1,3,5)}))
    compare('budget.csv',budgets,collect)
    print('''
## Сколько запросов планировать

Оценки A/A по всем входам после независимой проверки. На каждый текст предполагаются две пары AB/BA. Последние три столбца показывают необходимое число **разных текстов** при мощности 80% и двустороннем уровне значимости 5%. Это предварительные расчёты по малой выборке. MDE — расчётный минимальный обнаружимый прирост при текущем количестве текстов. SD даны в единицах логарифма. Нулевой межтекстовый компонент после усечения не доказывает отсутствия различий.''')
    header('Часы','Длина','Фаза','SD внутри','SD между','MDE','1%','3%','5%')
    for r in budgets:
        if r['dataset']=='pooled' and r['rounds']==2:
            tr(r['clock'],r['n'],r['phase'],fmt(float(r['within_sd']),4),fmt(float(r['between_sd']),4),
               fmt(100*float(r['mde']),2)+'%' if r['mde'] else '—',*(r[f'prompts_{g}pct'] for g in (1,3,5)))
    print('''
[Все сценарии бюджета](out/budget.csv) включают калибровочную оценку и экстраполяции на 4 и 8 раундов. Увеличение числа раундов снижает только внутритекстовую составляющую в принятой модели. Стоимость одного раунда — два запуска обеих фаз.

## Контроль скоростей

Медианы отдельных прогонов в токенах/с. P — prefill, G — generation. A — заново измеренный лидер V71 + V42. B — та же реализация под второй меткой. В этой диагностической таблице сравниваются медианы, выше для решения используются парные отношения. Внешний контроль Prism исторический, на совпадающих входах из V84 и V58. Для новых текстов сравнение с Prism не проводилось. Нельзя подставлять скорость другого входа.''')
    for clock,title in [('active','Занятый CPU'),('wall','Реальное время')]:
        print('\n### '+title)
        compare_speed(phases,clock)
    drift(phases)
    start=read(out/'startup.csv')[0]
    print(f"""
Одна загрузка модели заняла {fmt(float(start['load_wall_s']),2)} с по часам. Отдельный прогрев 16 + 1 занял {fmt(float(start['warm_wall_s']),2)} с. В основную серию они не включены. В основном A/A зарегистрировано {sum(int(r['majflt']) for r in phases if r['suite']!='positive')} крупных страничных ошибок, все такие вызовы сохранены.

[Протокол](PROTOCOL.md) · [Интерпретация и повтор](README.md) · [Пары](out/pairs.csv) · [Вызовы](out/runs.csv) · [Проверки логитов](out/checks.csv)""")

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    report(parser.parse_args().collect)
