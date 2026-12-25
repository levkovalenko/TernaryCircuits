"""Generate the evidence tables. No fitted parameters are read from test timings."""
from statistics import median,mean
import sys
from audit import out,exp,read,short,long

titles={'ru':'Русский','en':'Английский','code':'Python','fresh':'Новый код','legacy':'V58'}
labels={'stock':'Prism','v71':'V71 + V42','v81':'V81','v82':'V82','v83':'V83 ≈','v84':'V84 ≈'}
eos=(out/'eos.txt').read_text().strip()
def rows(label,table):
    return read(out/f'{label}-{table}.csv')
def number(x,n=3):
    return f'{x:.{n}f}'.replace('.',',')
def change(x):
    return f'{100*(x-1):+.2f}%'.replace('.',',')
def row(values):
    print('| '+' | '.join(values)+' |')
def heading(values):
    row(values)
    row(['---']+['---:']*(len(values)-1))
def rates(key,mode,phase,clock):
    if phase=='prefill': mode={'v83':'v71','v84':'v82'}.get(mode,mode)
    group=[r for r in data if r['case']==key and r['phase']==phase and r['version']==mode]
    assert all(int(r['tokens'])==(16 if phase=='decode' else 64 if key in short else 1000) for r in group)
    return [float(r[clock+'_tps']) for r in group]
def modes(key):
    return [m for m in labels if not (key in long and m=='v81')]
def get(keys,mode,phase,clock):
    # Every input gets one vote, regardless of the number of repeated runs.
    return median(median(rates(k,mode,phase,clock)) for k in keys)
def table(keys,clock):
    heading(['Вариант','Prefill','к Prism','к V71','Generation','к Prism','к V42'])
    for mode in modes(keys[0]):
        fields=[labels[mode]]
        for phase in ['prefill','decode']:
            speed=lambda m:get(keys,m,phase,clock)
            x=speed(mode)
            ext=number(x/speed('stock'),2)+'×'
            fields.extend([number(x),ext,change(x/speed('v71'))])
        row(fields)
    print()
def completed(v):
    return v[:v.index(eos)+1] if eos in v else v
def outputs(label,key,mode):
    result=[r['top'] for r in rows(label,'checks') if r['case']==key and r['version']==mode and r['run']=='0']
    assert len(result)==(17 if key in short else 24)
    return result[-17:]

partial='--short' in sys.argv
keys=short if partial else short+['fresh','legacy']
streams=['stock','mixed'] if partial else ['stock','mixed','long','original']
data=[r for label in streams for r in rows(label,'phases')]
if not partial:
    data.extend(dict(case='legacy',**r) for r in read(exp/'v58/out/phases.csv') if r['version']=='stock')
print('''# V81–V84 · Переносимость на других входах

Скорость полной Ternary Bonsai 2.5 27B PTQ1_0 на одном потоке EPYC 9V74, логический CPU 2. Единица измерения — токены/с. В каждой фазе сначала берём медиану повторов одного входа, затем медиану по входам одной длины. Знак ≈ означает приближённую генерацию. Проценты отражают изменение скорости относительно повторно измеренной связки V71 + V42.

- V81 меняет раскладку операндов четырёх токенов. V82 добавляет точное повторное использование одинаковых квантованных строк. При генерации обе используют V42.
- V83 использует снимок V71 и пропускает группы FFN при генерации. V84 запускает ту же генерацию со снимка V82. Их prefill взят из общего прогона соответствующей точной версии.
- На всех четырёх новых входах штатная Prism запускалась в этой серии. Для исторического входа использована [архивная Prism V58](../v58). Для каждого сравнения сверены входные токены.

## Три новых входа по 64 токена
''')
for clock,title in [('active','По занятому CPU'),('wall','По реальному времени')]:
    print('### '+title+'\n')
    table(short,clock)
if not partial:
    for key in ['fresh','legacy']:
        print('## '+titles[key]+' · 1000 токенов\n')
        for clock,title in [('active','По занятому CPU'),('wall','По реальному времени')]:
            print('### '+title+'\n')
            table([key],clock)
print('## Разброс по входам и повторам\n')
print('Указаны медиана и диапазон отдельных скоростей. Единственное число соответствует одному проходу.\n')
heading(['Вход','Вариант','Prefill CPU','Generation CPU','Prefill по часам','Generation по часам'])
for key in keys:
    for mode in modes(key):
        fields=[titles[key],labels[mode]]
        for clock in ['active','wall']:
            for phase in ['prefill','decode']:
                seq=rates(key,mode,phase,clock)
                fields.append(number(median(seq))+(f' ({number(min(seq))}–{number(max(seq))})' if len(seq)>1 else ''))
        row(fields)
print('''
## Парные замеры generation

V71, V81 и V82 используют одно и то же ядро V42. V83 и V84 также используют один алгоритм. Чтобы оценить вклад пропуска групп, сопоставляем V83 с V71 и V84 с V82 в одном раунде одного входа, со снимками одного prefill. Для проверки разброса сравниваем и два запуска V42 между собой. Показываем медиану индивидуальных отношений скорости, число побед и диапазон изменений по занятому CPU. Это дополнительный анализ после просмотра отдельных замеров. Число побед не является статистическим тестом.
''')
heading(['Вход','Сравнение','CPU','Побед','Диапазон CPU','По часам','Побед'])
for group,title in [(short,'64, все'),* [([k],titles[k]) for k in keys]]:
    def paired(a,b,clock):
        return [v/u for k in group for v,u in zip(rates(k,a,'decode',clock),rates(k,b,'decode',clock),strict=True)]
    for pairs,caption in [([('v82','v71')],'V42 / V42'),([('v83','v71'),('v84','v82')],'FFN / V42')]:
        both=lambda clock:[r for a,b in pairs for r in paired(a,b,clock)]
        cpu,wall=both('active'),both('wall')
        wins=lambda seq:f'{sum(x>1 for x in seq)}/{len(seq)}'
        row([title,caption,change(median(cpu)),wins(cpu),change(min(cpu))+' … '+change(max(cpu)),
             change(median(wall)),wins(wall)])
print('''
## Проверка переноса

Длина совпадения — максимальный непрерывный фрагмент, общий с входом V45, на котором снята калибровочная трасса V48. В показателях совпадения top-1 учитываем предсказания decode вплоть до первого EOS контрольного режима включительно. Сам первый токен выбран на prefill. Время генерации измерено на всех 16 шагах независимо от EOS, как в V58. Свободное продолжение кандидата обрезаем по его собственному EOS, пропущенные позиции считаем несовпадениями. Фиксированный режим получает одну и ту же историю V71. Он исключён из измерений скорости.
''')
heading(['Вход','Общий фрагмент','Prism и V71¹','V79 eighth, фикс.','V83/V84, фикс.','V83/V84, свободно','KL V79','KL V83/V84'])
for key in keys:
    label='mixed' if key in short else 'long'
    common=next(r['longest_shared_run'] for r in rows(label,'inputs') if r['case']==key)
    control=outputs(label,key,'v71')
    ref=completed(control)[1:]
    assert ref
    if key=='legacy':
        other=[r['top'] for r in read(exp/'v58/out/checks.csv') if r['version']=='stock' and r['run']=='0'][-17:]
    else:
        other=outputs('stock' if key in short else 'original',key,'stock')
    external=str(sum(a==b for a,b in zip(completed(control),completed(other))))+'/'+str(len(completed(control)))
    part=lambda mode:[r for r in rows(label,'quality') if r['case']==key and r['version']==mode][:len(ref)]
    def agree(seq):
        return f'{sum(a==b for a,b in zip(ref,seq))}/{len(ref)}'
    def fixed(mode):
        return agree([r['forced'] for r in part(mode)])
    def kl(mode):
        return number(mean(float(r['kl']) for r in part(mode)),5)
    free=completed([r['free'] for r in part('v83')])
    row([titles[key],common,external,fixed('eighth'),fixed('v83'),agree(free),kl('eighth'),kl('v83')])
print('''
¹ Для внешнего контроля также включён первый токен из prefill. Повторные запуски не добавляют новых наблюдений качества. Сравнение на фиксированной истории позволяет отличить локальное изменение предсказания от последствий ранее выбранного токена.

## Точное повторное использование

Данные одного prefill V82 на каждый вход. Удалённые строки учитывают совпадение всех байтов Q8 вместе с масштабами. Из-за дополнения до четвёрки сокращение числа фактически обрабатываемых строк может быть меньше. В знаменателе оценки — масса 397 многотокенных проекций. Четыре проекции последней позиции исключены.
''')
mats=read(exp/'v17/out/matrices.csv')
tail={'output.weight',*(f'blk.63.ffn_{family}.weight' for family in ('gate','up','down'))}
multi=[r for r in mats if r['name'] not in tail]
assert len(multi)==397
mass=sum(int(r['rows'])*int(r['groups']) for r in multi)
heading(['Вход','Вызовов с повторами','Совпавших строк','Сэкономлено строк после дополнения','Доля вычислений'])
for key in keys:
    part=[r for r in rows('mixed' if key in short else 'long','reuse') if r['case']==key and r['run']=='0']
    saved=sum(int(r['saved_lanes'])*int(r['rows'])*int(r['groups']) for r in part)
    full=(64 if key in short else 1000)*mass
    row([titles[key],str(len(part)),str(sum(int(r['n'])-int(r['unique']) for r in part)),
         str(sum(int(r['saved_lanes']) for r in part)),number(100*saved/full,5)+'%'])
print('''
[Методика, ограничения и выводы](README.md) · [Исходные вызовы](../v81/out) · [Разбивка на фазы и контрольные суммы](out)

Created using Bonsai by Prism ML. [Уведомления о весах и коде](../v4/upstream)''')
