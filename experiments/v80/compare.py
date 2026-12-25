"""Generate RESULTS.md from phase records. Run both version audits first."""
from pathlib import Path
from statistics import median,mean
import csv

root=Path(__file__).resolve().parents[1]
def read(version,table):
    with (root/version/'out'/f'{table}.csv').open() as f:
        return list(csv.DictReader(f))

names={'stock':'Prism ML (V58)','v71':'V71 + V42','one':'V79 one ≈','eighth':'V79 eighth ≈',
       'history':'V79 history ≈','v80':'V80'}
modes=['one','eighth','history']
data=read('v58','phases')+read('v79','phases')+read('v80','phases')
def rates(mode,phase,clock,rows=data):
    if mode in modes and phase=='prefill':
        mode='v71'
    part=[r for r in rows if r['version']==mode and r['phase']==phase]
    assert all(int(r['tokens'])==(1000 if phase=='prefill' else 16) for r in part)
    if rows is data:
        assert len(part)==((1 if mode=='stock' else 2) if phase=='prefill' else (5 if mode=='stock' else 8))
        assert [int(r['run']) for r in part]==list(range(len(part)))
    return [float(r[clock+'_tps']) for r in part]

def fmt(x,precision=3):
    return f'{x:.{precision}f}'.replace('.',',')
def change(x):
    return f'{(x-1)*100:+.2f}%'.replace('.',',')
def row(values):
    print('| '+' | '.join(values)+' |')

print('''# V77–V80 · Скорость полной Ternary Bonsai 2.5 27B

Один поток AMD EPYC 9V74, логический CPU 2. Один [запрос на 1000 токенов](../v58/out/prompt.ids), порции 7 × 128 + 104. Генерация начинается со снимка сразу после запроса. Для каждой фазы приведена медиана скоростей в токенах/с. Коэффициенты рассчитаны до округления.

- Внешний контроль — [штатный Prism ML из V58](../v58/README.md), архивный замер на том же GGUF и входе. Один prefill и пять серий по 16 шагов. В prefill зафиксирована 61 крупная страничная ошибка. Сравнение со штатным движком показывает масштаб разницы и зависит от условий запуска.
- Внутренний контроль — [V71](../v71) с однотокенным ядром V42, повторно измеренный в V79. Для него и V80 по два полных prefill и восемь серий по 16 шагов. V80 запущена отдельно после V79.
- Знак ≈ означает приближённую генерацию. Все три режима V79 разделяют одну пару измерений prefill с V71. Нулевое изменение в этой фазе задано конструкцией.
- [V77](../v77) и [V78](../v78) проверяют геометрию реальных проекций. Отдельных замеров скорости сети для них нет.
''')
for clock,title in [('active','По занятому CPU'),('wall','По реальному времени')]:
    print('## '+title+'\n')
    row(['Режим','Prefill','к Prism','к V71','Generation','к Prism','к V42'])
    row(['---']+['---:']*6)
    for name,label in names.items():
        fields=[label]
        for phase in ('prefill','decode'):
            speed=lambda mode:median(rates(mode,phase,clock))
            value=speed(name)
            fields.extend([fmt(value),fmt(value/speed('stock'),2)+'×',change(value/speed('v71'))])
        row(fields)
    print()
    old=read('v71','phases')
    historical=[median(rates('v71',p,clock,old)) for p in ('prefill','decode')]
    drift=[median(rates('v71',p,clock))/h for p,h in zip(('prefill','decode'),historical)]
    print(f'В исходной серии V71 получили {fmt(historical[0])} и {fmt(historical[1])} токена/с. '
          f'Изменение скорости самого контроля составило {change(drift[0])} и {change(drift[1])} соответственно.\n')

print("## Цена запроса с коротким продолжением\n")
print("Оценка в секундах по формуле 1000 / prefill + 16 / generation. Это сумма времён из медианных скоростей без загрузки модели. Доля prefill рассчитана по занятому CPU.\n")
row(["Режим","CPU, с","Доля prefill","По часам, с"])
row(["---"]+["---:"]*3)
for name,label in names.items():
    seconds=lambda phase,clock,n:n/median(rates(name,phase,clock))
    pre=seconds('prefill','active',1000)
    cpu=pre+seconds('decode','active',16)
    wall=seconds('prefill','wall',1000)+seconds('decode','wall',16)
    row([label,fmt(cpu,2),fmt(100*pre/cpu,1)+'%',fmt(wall,2)])
print()

print('## Разброс скорости по повторам, токенов/с\n')
row(['Режим','Prefill CPU','Prefill по часам','Generation CPU','Generation по часам'])
row(['---']+['---:']*4)
for name,label in names.items():
    fields=[label]
    for phase in ('prefill','decode'):
        for clock in ('active','wall'):
            xs=rates(name,phase,clock)
            fields.append(fmt(min(xs))+'–'+fmt(max(xs)) if len(xs)>1 else fmt(xs[0]))
    row(fields)
print('''
Для V79 ниже показана медиана **парных** отношений скоростей генерации к V42 и число побед из восьми раундов. Порядок менялся внутри каждого раунда. В таблицах выше использовано отношение медиан.
''')
row(['Режим','CPU','Побед','По часам','Побед'])
row(['---']+['---:']*4)
for name in modes:
    fields=[name]
    for clock in ('active','wall'):
        rs=[x/y for x,y in zip(rates(name,'decode',clock),rates('v71','decode',clock))]
        fields.extend([change(median(rs)),str(sum(r>1 for r in rs))+'/8'])
    row(fields)

print('''
## Совпадение с V71 + V42

Сравниваем 16 предсказаний после вызовов decode. Общий первый токен из prefill исключён. В одном тесте каждый режим продолжает свой ответ, в другом все получают [одни и те же токены](../v58/out/continuation.ids). Фиксированный тест исключён из измерений скорости. Сдвиг даже на один токен может сильно снизить позиционное совпадение при свободной генерации.
''')
checks=read('v79','checks')+read('v80','checks')
ref=[r for r in read('v58','checks') if r['version']=='stock' and r['run']=='0']
def first_run(name):
    return [int(r['top']) for r in checks if r['version']==name and r['run']=='0' and int(r['pos'])>=8]
target=first_run('v71')
assert len(target)==16
for name in ['v71','v80']:
    part=[r for r in checks if r['version']==name and r['run']=='0']
    assert len(part)==len(ref)==24
    assert [(r['pos'],r['top']) for r in part]==[(r['pos'],r['top']) for r in ref]
assert [r['sha256'] for r in checks if r['version']=='v71']==[r['sha256'] for r in checks if r['version']=='v80']
q=read('v79','quality')+read('v80','quality')
row(['Режим','Свободно, top-1','Начало до расхождения','Фиксировано, top-1','Средний косинус','Средний KL, нат'])
row(['---']+['---:']*5)
for name in [*modes,'v80']:
    part=[r for r in q if r['version']==name]
    assert len(part)==16
    match=[x==y for x,y in zip(first_run(name),target)]
    assert len(match)==16
    first=match.index(False) if False in match else 16
    fixed=sum(r['predicted']==r['reference'] for r in part)
    row([names[name],f'{sum(match)}/16',str(first),f'{fixed}/16',
         *[fmt(mean(float(r[k]) for r in part),5) for k in ('cosine','kl')]])
print('''
У V80 и V71 совпали хеши всех 160 пар векторов логитов (16 при обработке запроса и 144 при генерации с учётом повторов и фиксированной цепочки). Со штатным Prism совпали top-1 в 24 из 24 разных контрольных позиций. Побитового совпадения со штатным движком это не означает. По одной цепочке нельзя оценить общую точность на задачах.

## Решение

**Оставляем V71 + V42 для точной работы.** При 1000 входных токенов и 16 шагах продолжения на prefill уходит 96,4% времени занятого CPU. Самый быстрый по CPU приближённый вариант V79 eighth экономит в этой оценке всего 0,45 с на запрос и меняет три предсказания на фиксированной истории. Выигрыш по часам у history и eighth близок, диапазоны перекрываются. Ни один из трёх вариантов не сохраняет исходную последовательность.

**V80 сохраняем как эксперимент с памятью.** У всех 401 матрицы суммарно 5 401 113 474 байта данных, GGML выделяет 5 599 641 600 байт против 5 999 616 000 у V71. Экономия выделенной памяти составляет 6,67%. В prefill распаковка одной плитки обслуживает сразу несколько токенов. В генерации эту работу приходится повторять для каждого токена. По занятому CPU разница с контролем составляет −1,54% и −55,05% соответственно. Два прохода prefill не позволяют надёжно оценить столь малую разницу в первой фазе. Для точного компактного режима остаётся интереснее ранее измеренная [V57](../v58), которая при таком же размере выделенных тензоров давала 2,02 токена/с на генерации по CPU. Это историческое сравнение.

Следующий приоритет для сценария 1000 + 16 — точное ускорение prefill. Стоит проверить повторное использование распакованной плитки при разных размерах порции и выбирать расписание на отложенных замерах. Для длинной генерации баланс фаз будет другим.

## Что входит в измерения

Время охватывает llama_decode и llama_synchronize. Исключены загрузка модели, переупаковка, токенизация, сохранение и восстановление состояния, argmax и выгрузка логитов. Для скорости по CPU берём user + nice + system по /proc/stat на закреплённом процессоре. Это исключает учтённые steal, idle, iowait и IRQ. Остаются задержки памяти и возможная посторонняя работа на том же процессоре. Скорость по часам включает ожидание.

[Сырые данные V58](../v58/out/phases.csv) · [V79 и свежий контроль](../v79/out/phases.csv) · [V80](out/phases.csv) · [Как повторить и выводы](README.md)

Для проверки из корня проекта запустить `bash experiments/v80/verify.sh`.

Created using Bonsai by Prism ML. [Уведомления о весах и коде](../v4/upstream)''')
