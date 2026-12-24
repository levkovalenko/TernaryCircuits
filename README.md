# TernaryCircuits

Можно ли скомпилировать фиксированные веса тернарной нейросети в короткую программу из сложений и вычитаний? На матрицах **Ternary Bonsai 2.5 27B** мы проверяем, какие промежуточные суммы можно вычислить один раз для нескольких выходов, как сохранить точность и когда такая программа выигрывает у компактного ядра на CPU.

## Базовая версия для сравнений

**V42, блок 16**, в [сборке v45](https://github.com/levkovalenko/TernaryCircuits/tree/5717d3b69372d26c992b3605b575f73258eeb58d/experiments/v45). Упакованные веса 401 матрицы занимают 5 999 616 000 байт. Контрольный сценарий — [1024 токена](experiments/v45/out/prompt.ids) порциями по 128 и 16 шагов жадной генерации. Для сравнения проверяем [логиты на 24 позициях](experiments/v45/out/checks.csv), отдельно измеряем prefill и decode по занятому CPU и по часам. Историческая точка на EPYC 9V74 — 5,62 и 2,51 токена/с по занятому CPU. Для оценки ускорения используем свежий контроль в той же сборке.

## Что удалось установить

**[v58 · Сравнение со штатным Prism ML](experiments/v58/README.md)**. На одном потоке EPYC 9V74 с 1000 входных токенов у штатной сборки получили 0,583 токена/с на prefill и 0,564 на генерации по часам. У v46 с ядром генерации v42 получили 5,285 и 2,074 токена/с. Выигрыш составил 9,06× и 3,67×. Один prefill на сборку, пять повторов по 16 шагов генерации из одного контекста. Совпали все 16 выборов токена, сами логиты отличаются. Формат v57 занял на 400 МБ меньше v46, но устойчивого ускорения относительно v49 при том же объёме весов не показал. [Данные по повторам](experiments/v58/out/phases.csv).

В [v53](experiments/v53/README.md)–[v56](experiments/v56/README.md) на 321 фрагменте по 64 × 32 лучше всего сработал [жадный поиск общих пар](experiments/v54/README.md). Потребовалось 189 394 сложения вместо 421 525 в прямой схеме. Эти графы не входят в замеры скорости v58.

**[v49 · Быстрее при том же объёме весов](experiments/v49/README.md)**. После контекста в 1024 токена сравнили три ядра в одной сборке на одном потоке EPYC 9V74. Четыре повтора по 16 шагов генерации из одинакового состояния, отдельная загрузка на раскладку. Медианы по занятому CPU — 1,48 токена/с у v39 и 2,21 у v49 при 5,60 ГБ весов у обеих. У v42 — 2,60 токена/с при 6,00 ГБ. [Результаты по часам и разброс](experiments/v49/out/replay.txt). В отдельной серии v49 прошла три полных сценария 1024 + 16 с пиком RSS 6,40 ГБ.

[Профиль v48](experiments/v48/README.md) показал, что на матричные вызовы приходится 79,31% времени генерации по часам. [Поиск общих сумм v50](experiments/v50/README.md) дал экономию 30,45% в прямой схеме сложений для 80 пар, но замедлил SIMD-расчёт. [На 63 переходах v51](experiments/v51/README.md) не повторилась целиком ни одна группа Q8. [Границы v52](experiments/v52/README.md) показывают, что запас по объёму от v49 до плотного предела универсального фиксированного кода составляет 2,29% при неизменных масштабах.


**[v46 · Prefill](experiments/v46/README.md) и [v47 · Генерация](experiments/v47/README.md)**. На 1024 токенах b32F из v46 с общей маской для двух токенов выиграл у v42 во всех трёх сравнениях по занятому CPU. Медианы скорости 6,11 против 5,80 токена/с. Медиана парного прироста +6,41%. По часам выигрыш неустойчив, медианы времени 213,20 и 210,71 с соответственно. Простое увеличение блока до 32 без изменения вычислений не помогло.

Для генерации оставляем v42. Ни один из четырёх вариантов v47 не ускорил её устойчиво за пять раундов. [Проверка связки](experiments/v47/out/combined.txt) в новом процессе с b32F на входе и v42 на генерации дала 203,69 с по часам за один проход 1024 + 16, пик RSS 6,80 ГБ. Все 496 проверенных векторов логитов совпали с эталоном v45. [Сравнения по раундам](experiments/v47/out/summary.txt).

**[v45 · Контекст 1024 токена](experiments/v45/README.md)**. На одном потоке EPYC 9V74 быстрее всего оказалась v42. На обработку входа и 16 шагов генерации у неё ушло 243 с по часам, у v39 — 271 с, у v25 — 357 с. Вход подавался восемью порциями по 128 токенов без сброса состояния. Медианы трёх проходов, скорости в токенах/с.

| Ядро | Веса, ГБ | Prefill CPU | Decode CPU | Prefill по часам | Decode по часам |
|---|---:|---:|---:|---:|---:|
| v42, блок 16 | 6,00 | 5,62 | 2,51 | 4,35 | 2,02 |
| v39, блок 16 | 5,60 | 5,22 | 1,09 | 4,05 | 0,87 |
| v25, блок 4 | 6,80 | 3,74 | 2,29 | 2,93 | 1,86 |

У v42 основная экономия времени относительно v25 приходится на prefill. Диапазоны скорости генерации по часам у этих версий перекрываются. Совпали все 216 векторов логитов на соответствующих позициях. [Диапазоны замеров](experiments/v45/out/summary.txt) · [Вход](experiments/v45/out/prompt.txt)

**Что изменилось в v41–v44.** На полной модели и входе из 16 токенов выгоднее раскрывать веса сразу на 16 токенов. При переходе от блока 5 к 16 у [v39 в тесте v41](experiments/v41/README.md) получили 3,45 → 5,21 токена/с по занятому CPU, у [v42](experiments/v42/README.md) — 3,67 → 5,57. Медианы парного прироста составили +48,9% и +52,8%. У каждой реализации три победы из трёх в своей сборке. На других длинах такой размер блока пока не проверен.

Семибитные индексы v42 занимают 6,00 ГБ с масштабами против 6,80 ГБ у v25 для 401 матрицы. В [контроле без mmap](experiments/v42/out/resident.txt) на одном потоке EPYC 9V74 при пяти входных токенах и шести шагах генерации скорость по занятому CPU выросла с 3,14 до 3,79 токена/с на prefill и с 2,31 до 2,52 на decode. По часам весь сценарий занял 5,60 с вместо 5,83 с. На генерации по часам прирост всего 1,4%, диапазоны трёх повторов у двух реализаций перекрываются. Загрузка и прогрев исключены.

[В v43](experiments/v43/README.md) только 0,0114% проверенных фрагментов позволили обойтись без расширения int8. [В v44](experiments/v44/README.md) разложение Штрассена сократило число скалярных умножений на 9,87% при пяти входных токенах, но снизило скорость prefill на 11,4% относительно прямого расчёта той же разрядности. Все 313 сохранённых векторов логитов прошли проверку для соответствующих входов и позиций.

**Что изменилось в v38–v40.** На полной Ternary Bonsai 2.5 27B с 401 упакованной матрицей проверили [совместный синтез для троек](experiments/v38/README.md), [раскрытие компактных кодов перед VNNI](experiments/v39/README.md) и [выбор ядра по форме матрицы](experiments/v40/README.md). На одном потоке EPYC 9V74 сравнили пять входных токенов и шесть фиксированных шагов генерации. Медианы трёх проходов для каждого режима, токенов/с по занятому CPU. Последняя колонка — медиана времени всего сценария по часам, без загрузки и прогрева.

| Режим | ГБ весов | Prefill CPU | Decode CPU | Время по часам, с |
|---|---:|---:|---:|---:|
| Ядро v25 на всех матрицах без кэша проекций | 6,800 | 3,226 | 2,353 | 5,401 |
| v40 free | 6,800 | 2,778 | 2,290 | 5,405 |
| v40 auto40 | 5,993 | 2,778 | 1,392 | 9,043 |
| v40 compact | 5,600 | 3,030 | 1,299 | 8,766 |
| v39, повтор | 5,600 | 3,356 | 1,282 | 8,254 |

Блочное ядро v25 и free завершили сценарий практически за одно время. На одиночном токене оба используют одно ядро v17. В двух загрузках v39 получили 3,289 и 3,356 токена/с на prefill по занятому CPU. Компактный код экономит 1,20 ГБ весов, но дороже на decode. В v38 устойчивого выигрыша от синтеза таблиц не обнаружено. Все 27 хешей логитов совпали с VNNI v23. [Полная сводка с ожиданиями и страничными ошибками](experiments/v40/out/comparison.txt). Серии между раскладками непарные. Длинные промпты не проверялись.

**Память и скорость полной сети.** В [v37](experiments/v37/README.md) сравнили три формата 401 матрицы на одном потоке EPYC 9V74. В сериях без страничных ошибок с вводом-выводом получили следующие медианы токенов/с за три прохода. Каждая строка относится к отдельной загрузке. Измеряли пять токенов prefill и шесть фиксированных шагов decode.

| Вариант | Веса с масштабами, ГБ | Prefill CPU | Decode CPU | Prefill по часам | Decode по часам |
|---|---:|---:|---:|---:|---:|
| v17 VNNI, повтор | 6,800 | 2,618 | 2,120 | 2,046 | 1,661 |
| v37, FFN в формате v35 | 5,997 | 1,799 | 1,662 | 1,331 | 1,228 |
| v35, три коротких таблицы | 5,600 | 1,706 | 1,446 | 1,322 | 1,105 |

В первом запуске v17 на шесть шагов приходилось по 656 страничных ошибок с вводом-выводом. Скорость decode составила 1,299 токена/с по занятому CPU и 0,605 по часам. [Сохранены обе серии](experiments/v37/out/diagnostics.txt). CPU учитывает user + nice + system закреплённого vCPU. Задержки доступа к памяти могут оставаться. Расход памяти в таблице не включает контекст и рабочие буферы.

**Коды восьмёрок.** Из [22 разбиений](experiments/v34/README.md) выбрали 3+2+3 для [v35](experiments/v35/README.md). Одно умножение и сдвиги позволяют получить два адреса из байта. Третий занимает пять бит. По [частотам во всех матрицах](experiments/v36/README.md) идеальная длина при независимом кодировании восьмёрок даёт 5,470 ГБ с масштабами до учёта индексов. Из потенциальной экономии в 129 МБ лишь около 1,14 МБ объясняется неравномерностью частот.

**Локальность вычислений.** В [v32](experiments/v32/README.md) удалось уменьшить буфер графа до 162 ячеек без пересчёта узлов. В [v33](experiments/v33/README.md) код восьмёрки разделили на два адреса по четыре трита, сохранив 5,60 ГБ весов. На одном потоке EPYC 9V74 в трёх раундах полная модель ускорилась в 1,99 раза на prefill и в 2,11 раза на генерации по занятому CPU относительно арифметических таблиц восьмёрок. Медиана v33 по занятому CPU составила 1,020 токена/с в каждой фазе. Прямое VNNI v17 по прежним замерам быстрее и использует 6,80 ГБ весов.

**Минимальный граф для словаря восьмёрок.** По [полному проходу v28](experiments/v28/README.md) 69,11% восьмёрок повторяются в своей позиции с точностью до общего знака. Для четырёхбитных счётчиков полного словаря [v31](experiments/v31/README.md) достигла доказанного минимума в 6 639 одновыходных узлов LUT3. На полной Bonsai по занятому CPU схема проиграла арифметическому построению тех же таблиц 7,75% на prefill и 7,95% на генерации по медиане трёх пар. Граница относится только к выбранному кодированию выходных функций.

**Гибрид VNNI и общих входов.** В [v25](experiments/v25/README.md) на пяти токенах prefill получили +16,96% к v17 по занятому CPU, а в [повторной серии v27](experiments/v27/README.md) +2,42% и 5 побед из 8. Это медианы парных изменений. В повторной серии у гибрида 2,994 токена/с против 2,933 у v17. Вклад группировки при обработке пяти токенов вместе составил +0,90% при четырёх победах из восьми. Для генерации в v25 изменение −0,06%. Устойчивое ускорение пока не подтверждено. Формат весов сохранился, 6,80 ГБ на 401 матрицу.

**Булева ветка.** В [v26](experiments/v26/README.md) заменили взвешивание счётчиков единиц на VNNI. На одном потоке EPYC 9V74 парная медиана скорости по занятому CPU снизилась относительно v19 на 13,8% в prefill и на 11,1% в генерации. Во всех 30 проходах v25 и v26 хеши семи полных векторов логитов совпали с контролем v23.

**Повторы для v20 и v21.** В [v24](experiments/v24/README.md) проверили четыре табличных варианта на полной модели. Из 24 проходов лучшие медианы по занятому CPU у большой v20 — 0,503 токена/с на prefill и 0,482 при генерации. По часам обе v20 дали около 0,344 токена/с генерации. Упаковка в 11 бит в большой v21 уменьшила готовые таблицы на 31%, но снизила скорость генерации по занятому CPU на 20,6%. Все 24 прохода воспроизвели логиты VNNI v17 на семи позициях. [Общая таблица для v23 и v24](experiments/v24/out/comparison.txt)

**Повторные измерения на одном потоке.** В [v23](experiments/v23/README.md) VNNI v17 лидирует по медиане шести проходов. Фактически это 1,911 токена/с на prefill и 1,559 на генерации. По занятому времени виртуального процессора получаем 2,440 и 2,045 соответственно. У v19 фактическая генерация составила 1,391 токена/с, у исходной модели 0,495. В разнице между быстрым и медленным проходами генерации VNNI на долю ожидания гипервизора приходится около 58%. [Сводка и диапазоны](experiments/v23/out/summary.txt) · [Счётчики](experiments/v23/out/phases.csv)

В [v23](experiments/v23/METHOD.md) и v24 повторяем загрузки, в v25–v27 чередуем совместимые режимы внутри одной загрузки на серию. Раздельно показываем скорость по часам и за занятое время CPU. Прогрев и загрузка весов исключены из времени обработки токенов. В v27 измеряем только prefill.

**Замеры v19–v21 на полной сети.** В [v22](experiments/v22/README.md) самый быстрый новый вариант v19 дал 0,533 и 1,213 токена/с. VNNI v17 на тех же входах показала 0,478 и 1,743, исходная модель — 0,485 и 0,508. После повторной загрузки лидер сменился. В [парном тесте](experiments/v22/out/paired.txt) на половинах матриц VNNI выиграла у v19 в 4 012 из 4 812 пар. Суммарное время проекций у v19 в 1,39 раза больше. Среди табличных схем быстрее остальных в этой серии была v20 с int16, 0,364 токена/с. Все новые варианты воспроизвели логиты VNNI побитово на семи проверенных позициях. [Сырые данные и сводка](experiments/v22/out) · [Методика](experiments/v22/METHOD.md)

**Общие входы и память таблиц.** В [v20](experiments/v20/README.md) совместное вычисление проекций с общим входом снижает расчёт для 401 матрицы до **3 664 016 384 сложений и вычитаний на токен**. Это на 9,73% меньше v17. В [v21](experiments/v21/README.md) этот план требует 72 184 байта упакованных таблиц. При бюджете 32 КиБ и одном проходе получаем 3 930 744 464 операции. В [v19](experiments/v19/README.md) с точностью до знака повторяются 70,66% отрезков длины 8 и лишь 8 из 25 067 520 направлений длины 32. Проверки целых сумм охватывают MLP блоков 0, 31 и 63. Скорость полной сети приведена в [v22](experiments/v22/README.md).

**Геометрия и булевы схемы.** В [v18](experiments/v18/README.md) проверили точность двух компактных схем и битового вычисления на 25 067 520 произведениях длины 32. Для всех 401 матриц расчёт даёт 3,887 млрд сложений при пике таблиц 104 992 байта или 4,089 млрд при 26 264 байтах. Простые переходы между строками по расстоянию Хэмминга проигрывают v17 уже по нижней границе на трёх MLP. Скорость v18 пока не измерялась. [Сводка](experiments/v18/out/summary.txt)

**Полная сеть на CPU.** В [v17](experiments/v17/README.md) запустили Ternary Bonsai 2.5 27B целиком. Компиляция 401 тернарной проекции во всех 64 блоках и выходе на словарь уменьшила число сложений внутри групп с 17,01 до 4,06 млрд на токен. По времени табличный граф проиграл штатному PTQ1_0. На полной модели VNNI и PQ2 поменялись местами при повторной загрузке. В парном тесте на равных половинах проекций VNNI выиграло 4 716 из 4 812 сравнений и затратило суммарно в 2,56 раза меньше времени. [Парный тест](experiments/v17/out/paired.txt) · [Первый замер и контроль с обратным порядком](experiments/v17/out/summary.txt) · [Методика](experiments/v17/METHOD.md)

**Отправная точка.** На один токен в MLP блока 0 приходится 267 386 880 позиций весов. Если пропустить нули и независимо сложить ненулевые слагаемые в каждой группе из 128 входов, получим **177 647 013** сложений и вычитаний. Совместное вычисление уменьшило этот счётчик в 4,99 раза при глубине 7 и в 5,08 раза при глубине 8. [Сравнение в одних единицах](experiments/v16/README.md)

**Лучший найденный граф для блока 0 при минимальной глубине 7** содержит **35 633 989** бинарных сложений и вычитаний. В [v15](experiments/v15/README.md) получили произведения разреженных тернарных матриц и улучшили все 528 групп трёх MLP относительно v12. Глобальный минимум числа операций остаётся открытым. [Сводка](experiments/v15/out/summary.txt) · [Пример глубины 7](experiments/v15/out/down-h7.npz)

**Цена дополнительного уровня.** При глубине 8 в блоке 0 получено **34 982 905** операций. Относительно v12 это на 1,95% меньше арифметики и на 2,78% больше ссылок на операнды после устранения копий. Результат с глубиной 8 вынесен за пределы таблицы сравнения при глубине 7. [Пример глубины 8](experiments/v15/out/down-h8.npz) · [Сравнение при разной цене ссылок](experiments/v15/out/tradeoff.txt)

**Можно ли дойти до 25 млн?** В [v16](experiments/v16/README.md) доказали, что при сохранении оплаченного словаря v15 и независимых деревьях выходов требуется минимум 29 340 947 операций для словаря H7 и 26 391 542 для H8. В более общем классе вопрос открыт. Для сборки только из целых сегментов v15 минимум в блоке 0 заключён между 37 368 374 и 37 427 121. После сжатия программа H7 занимает 76,73 МБ против 54,31 МБ кодов весов без масштабов. [Доказательства](experiments/v16/bounds.md) · [Результаты трёх блоков](experiments/v16/out/summary.txt)

**Память графа.** В [v11](experiments/v11/README.md) перестановка строк уменьшила пик одновременно хранимых значений во всех 528 группах трёх MLP. Для блока 0 получили 84 270 → 61 880 при тех же 35 679 084 операциях v10. При лимите 58 000 пересчёты добавили 0,423%. Оценка охватывает входы, словарь и временные пары. Расписание измерено на исходных графах v10. [Исполнение одной группы](experiments/v11/out/replay.txt)

**Структура весов.** В [v12](experiments/v12/README.md) независимо перемешали веса внутри строк с сохранением числа −1, 0 и +1. Для 36 групп суммарная стоимость в среднем выросла на 0,032%. В этой выборке почти весь выигрыш от разделения вычислений воспроизводится на перемешанных матрицах.

| Метод | Операции в тернарной части MLP блока 0 | Сэкономлено к предыдущей строке |
|---|---:|---:|
| [v5 · Ограничение глубины](experiments/v5/README.md) | 37 672 081 | — |
| [v6 · Пары и компенсации](experiments/v6/README.md) | 36 083 980 | 1 588 101 |
| [v7 · Несколько потребителей](experiments/v7/README.md) | 36 063 429 | 20 551 |
| [v8 · Локальные обмены и выбор порядка](experiments/v8/README.md) | 35 890 319 | 173 110 |
| [v10 · Избыточный словарь](experiments/v10/README.md) | 35 679 084 | 211 235 |
| [v12 · Альтернативные планы и перенумерация входов](experiments/v12/README.md) | 35 678 955 | 129 |
| [v15 · Разреженные множители, глубина 7](experiments/v15/README.md) | 35 633 989 | 44 966 |

**Граница применимости смены базиса.** В [v9](experiments/v9/README.md) показано, что внутри каждой из 648 проверенных групп gate, up и down обратимая замена входного базиса с сохранением тернарности допускает только перестановки и смены знаков. Здесь gate и up проверяются по отдельности. Результат оставляет открытым поиск избыточных словарей и схем с нетернарными промежуточными коэффициентами. [Проверка по группам](experiments/v9/out/summary.txt)

**Если разрешить целые коэффициенты до ±3**, один базис на группу при независимом сведении строк всё равно потребует не менее 51 267 072 сложений в блоке 0 даже при бесплатном построении базиса и умножении на коэффициенты. [Доказательство, границы для ±2…±6 и несколько базисов](research/basis/README.md).

**Несколько базисов.** В [v13](experiments/v13/README.md) нашли точные минимумы на трёх входах и построили семейства базисов для всех 528 групп v10. Первой группе gate + up блока 0 достаточно 4 063 базисов. При сохранении списков слагаемых v10 нужно хотя бы 899. Сокращения числа операций относительно v12 пока нет. [Сводка](experiments/v13/out/summary.txt) · [Проверка одной группы](experiments/v13/replay.py)

**Деревья базисов.** В [v14](experiments/v14/README.md) доказали, что при 63 элементарных заменах на группу одно дерево потребует не менее 88 661 379 операций для блока 0. Для независимых сегментов построили гибридный граф. На восьми входах он вычисляет все 3 272 нетривиальные формы с минимальной глубиной каждой, используя 88 сохраняемых сумм и один временный слот сверх входов, выходов и маршрутизации. [Исполнение](experiments/v14/out/replay.txt) · [Сводка](experiments/v14/out/summary.txt)

**Проверка на CPU.** На одном потоке AMD EPYC 9V74 при batch = 1 медиана времени MLP блока 0 составила **6,25 мс** против **12,42 мс** у графа на операциях форка Prism ML. Это результат ядра v4 на синтетических активациях, 180 пар измерений. Эти замеры не позволяют оценить скорость графов v6–v8, v10–v15 или генерации всей модели. [Условия и точность](experiments/v4/README.md) · [Исходные измерения](experiments/v4/out)

**Почему важны обе метрики.** Прямое разворачивание графа gate в ассемблер в v2 заняло 33,45 мс против 1,82 мс у двухбитного ядра VNNI. Число узлов само по себе плохо предсказывает время исполнения. [Результаты для всей проекции](experiments/v2/v2/full.csv)

## История работы

| Этап | Задача и вывод | Коммит |
|---|---|---|
| [v1 · Поиск графов](experiments/v1/README.md) | Деревья, общие подвыражения и точный поиск на малых матрицах. Для gate получили 12 493 034 узла вместо 59 215 915 при независимом вычислении строк. | [b2d5ea7](https://github.com/levkovalenko/TernaryCircuits/commit/b2d5ea7aaedd71b9cc14998b0d74a0c836457288) |
| [v2 · Генерация x86-64](experiments/v2/README.md) | Собрали скалярный и векторный ассемблер, сравнили с таблицами и VNNI, исследовали совместное вычисление gate и up. | [cfe7e21](https://github.com/levkovalenko/TernaryCircuits/commit/cfe7e21af00f464601600c5cb9ea8235f258de44) |
| [v3 · Факторизация](experiments/v3/README.md) | Общий словарь, селекторы и C ABI. На 32 векторах получили 35,65 мс против 42,55 мс у VNNI8. При batch = 1 выиграл VNNI. | [786cf40](https://github.com/levkovalenko/TernaryCircuits/commit/786cf404bcfd8f0b577275981be9782daa729dc9) |
| [Плотные матрицы](experiments/dense/DENSE.md) | Однопоточные FP32, FP16, BF16, INT8 и два компактных представления на одном входе. | [d832178](https://github.com/levkovalenko/TernaryCircuits/commit/d832178b6427b4c012f74cb62b56067203950335) |
| [Предварительная проверка Prism](experiments/prism/README.md) | Выявили разницу в стоимости подготовки входов FP32 и INT8. | [a6ea156](https://github.com/levkovalenko/TernaryCircuits/commit/a6ea156d902c0e3b6750b882a6fb6c0f091936eb) |
| [v4 · Полный FFN](experiments/v4/README.md) | Одинаковые входы, gate, up, нелинейность и down. Измерили вклад отдельных оптимизаций и численную ошибку. | [d036882](https://github.com/levkovalenko/TernaryCircuits/commit/d036882033030895b8aa5b95fae0af10905b5c96) |
| [v5 · Глубина и масштабы](experiments/v5/README.md) | Построили схемы глубины 7 для 176 групп. Изучили разбиения разной ширины, точные масштабы и ограничения памяти. | [eceea9b](https://github.com/levkovalenko/TernaryCircuits/commit/eceea9beff3f289c29e6dcd2d0fc68d170dc745c) |
| [v6 · Компенсация](experiments/v6/README.md) | Разрешили взаимное уничтожение слагаемых, проверили перенос метода на блоки 31 и 63. | [f0bce0f](https://github.com/levkovalenko/TernaryCircuits/commit/f0bce0fd206422335d013f9403472b47763bc4db) |
| [v7 · Несколько потребителей](experiments/v7/README.md) | Сравнили два порядка выбора общих сумм на 528 группах и оценили память. Отдельно проверили [глубину 8](experiments/v7/out/pilot.csv). | [c593d6f](https://github.com/levkovalenko/TernaryCircuits/commit/c593d6fa6b855863007d5a25fec209475dbee90f) |
| [v8 · Обмены](experiments/v8/README.md) | Заменяли одно решение двумя совместимыми и проверили влияние порядка кандидатов. | [e8c8191](https://github.com/levkovalenko/TernaryCircuits/commit/e8c8191106b1fa92a05eb69cc7ccf30dd9eccee5) |
| [v9 · Смена базиса](experiments/v9/README.md) | Вывели достаточный критерий и проверили его на 648 матрицах трёх блоков. | [03148e0](https://github.com/levkovalenko/TernaryCircuits/commit/03148e0c056d1eea6ed4b77f03e692080afd4652) |
| [v10 · Избыточный словарь](experiments/v10/README.md) | Измерили выигрыш от новых общих сумм, проверили целочисленные остатки и [экспортировали одну группу](https://github.com/levkovalenko/TernaryCircuits/commit/dd519030da02d92ed4b006893fb07389b0282a5a). | [a2d5473](https://github.com/levkovalenko/TernaryCircuits/commit/a2d547346bd0deedb40576bb0c5333e9032024ee) |
| [v11 · Расписание](experiments/v11/README.md) | Переставили строки, доказали оптимальность пересчётов при фиксированном порядке и проверили ограниченный буфер. | [22c423b](https://github.com/levkovalenko/TernaryCircuits/commit/22c423bacfda79fe75bcbfd4d3c3eca96ce25c0a) |
| [v12 · Контрольные матрицы](experiments/v12/README.md) | Проверили 360 графов и перенесли лучшие эквивалентные схемы на исходные координаты. | [3779767](https://github.com/levkovalenko/TernaryCircuits/commit/3779767699e84836a03c0f61ec54770c509cc9ca) |
| [v13 · Множество базисов](experiments/v13/README.md) | Сравнили базисы со свободным словарём, проверили локальные покрытия и собрали целые строки в общие базисы. | [a1e5132](https://github.com/levkovalenko/TernaryCircuits/commit/a1e513297bee547156a81ec6a90295132c542dcf) |
| [v14 · Деревья базисов](experiments/v14/README.md) | Сравнили деревья и общие графы точным перебором, проверили независимый выбор ветвей и глубину локальных словарей на 528 группах. | [aaa254d](https://github.com/levkovalenko/TernaryCircuits/commit/aaa254db94f23de40ba1ea66fc9e5a9f23b04bb3) |
| [v15 · Многоступенчатая факторизация](experiments/v15/README.md) | Проверили 1 056 произведений, сравнили арифметику и число обращений к операндам при двух ограничениях глубины. | [18363b0](https://github.com/levkovalenko/TernaryCircuits/commit/18363b06c02d8dc0bf24897ee393bfbf81bfba43) |
| [v16 · Нижние границы и сжатие графа](experiments/v16/README.md) | Оценили достижимость 20–25 млн операций и проверили три способа записи программы. | [8ee5458](https://github.com/levkovalenko/TernaryCircuits/commit/8ee5458d6d64358ce6bd451ca802a155614cae68) · [e48e31a](https://github.com/levkovalenko/TernaryCircuits/commit/e48e31ac501ac00ce4f92e53dd8ddbbc47cd3991) |
| [v17 · Вся сеть на CPU](experiments/v17/README.md) | Сравнили два пути Prism, табличный граф и VNNI на 401 проекции, выполнили парный контроль. | [ac62cca](https://github.com/levkovalenko/TernaryCircuits/commit/ac62cca1b51438410e01135a422daaf7bfd0571d) · [f9cb867](https://github.com/levkovalenko/TernaryCircuits/commit/f9cb867ed9c1f43d8fe8da12bef4ea1cf5e00e01) · [f619dde](https://github.com/levkovalenko/TernaryCircuits/commit/f619dde77d0f5242a14a9577b0e78a60d573642a) · [7c1cd09](https://github.com/levkovalenko/TernaryCircuits/commit/7c1cd095fcf3ce6948efe702cbddb8bcf89922c4) |
| [v18 · Геометрия и кодирование](experiments/v18/README.md) | Проверили предел переходов между строками, симметрию знаков, упаковку индексов и битовые плоскости. | [b2ff49a](https://github.com/levkovalenko/TernaryCircuits/commit/b2ff49ae3b7efb9c55116552e36c767087e2f2dc) · [6438569](https://github.com/levkovalenko/TernaryCircuits/commit/6438569244b1a85ba2361a9167bf87c564a73103) |
| [v19 · Булевы функции](experiments/v19/README.md) | Проверили повторяемость функций на отрезках и общие поправки для 16 выходов. | [dff7ca1](https://github.com/levkovalenko/TernaryCircuits/commit/dff7ca1f4bf71a215a3d5cce86eb64c0a77f297b) |
| [v20 · Деревья и общие входы](experiments/v20/README.md) | Получили нижнюю границу для деревьев со скрытыми вершинами и объединили 401 проекцию в 257 наборов. | [22bd360](https://github.com/levkovalenko/TernaryCircuits/commit/22bd360088166014c5465fafe1e78dd4e85ffcf7) |
| [v21 · Порядок вычисления](experiments/v21/README.md) | Проверили 11-битные таблицы и оценили объём записи промежуточных результатов при нескольких проходах. | [fcf3c8a](https://github.com/levkovalenko/TernaryCircuits/commit/fcf3c8a1b62579e66325e14734e14fc013320227) |
| [v22 · Скорость полной сети](experiments/v22/README.md) | Измерили v19–v21, повторили контрольные режимы v17 и сравнили VNNI с битовыми плоскостями внутри одних проходов. | [4b1ad29](https://github.com/levkovalenko/TernaryCircuits/commit/4b1ad29f7e58ac4b05e98d17feb7bc24c06b1418) · [906f7f7](https://github.com/levkovalenko/TernaryCircuits/commit/906f7f760fff88827d8ca55ad1d8ea343f5c6834) · [c33be53](https://github.com/levkovalenko/TernaryCircuits/commit/c33be531eb2a4a66daea9ef682c03a51aef2a6d6) · [a551f99](https://github.com/levkovalenko/TernaryCircuits/commit/a551f991840d2828658ad38a5c294d4aab2d7e11) |
| [v23 · Повторные замеры](experiments/v23/README.md) | Три загрузки на вариант, по два прохода. Разделили prefill, генерацию и ожидание vCPU. | [31166bb](https://github.com/levkovalenko/TernaryCircuits/commit/31166bb92e2547f80fec16eff353ecc00417776d) · [268c4df](https://github.com/levkovalenko/TernaryCircuits/commit/268c4dfea6c0b1a157787f572d806dce87666420) · [3274803](https://github.com/levkovalenko/TernaryCircuits/commit/3274803fefc069e24f3412148ecdf7a581c9e585) |
| [v24 · Табличные варианты](experiments/v24/README.md) | Сравнили v20 и v21 с большими и компактными таблицами по протоколу v23. | [9ce8d71](https://github.com/levkovalenko/TernaryCircuits/commit/9ce8d7145ae1af8326ef67d01288429b0b4079b9) · [b8e7958](https://github.com/levkovalenko/TernaryCircuits/commit/b8e7958777cedfe3d1da98ab827f59080039db16) · [3ffccfb](https://github.com/levkovalenko/TernaryCircuits/commit/3ffccfbb32535c73a1a3bb342bd1cc1ae787b115) |
| [v25 · Гибрид VNNI](experiments/v25/README.md) | Сравнили общий вход проекций и чтение весов для пяти токенов. Проверили prefill и генерацию. | [7fcfcef](https://github.com/levkovalenko/TernaryCircuits/commit/7fcfcef225c281301217343ab6d131d008f4c232) |
| [v26 · Булева редукция](experiments/v26/README.md) | Проверили взвешивание результатов popcount через VNNI против сдвигов v19. | [08879c3](https://github.com/levkovalenko/TernaryCircuits/commit/08879c389b9a32fed5c5ca017294cf10166ffc42) |
| [v27 · Разделение эффектов](experiments/v27/README.md) | Сравнили четыре комбинации двух оптимизаций prefill при новой загрузке модели. | [89807b2](https://github.com/levkovalenko/TernaryCircuits/commit/89807b2e8b1889bff86891b95a8833dbc903e62a) |
| [v28 · Общие графы решений](experiments/v28/README.md) | Измерили повторяемость восьмёрок на всех 401 матрицах и построили ROBDD. | [cbd911f](https://github.com/levkovalenko/TernaryCircuits/commit/cbd911f4017f22c0a77967c95dab8a046cb40c81) |
| [v29 · AND и инверсия](experiments/v29/README.md) | Сравнили три порядка построения сумматоров в AIG. | [07e8095](https://github.com/levkovalenko/TernaryCircuits/commit/07e8095d453c68b34b3f9a9de75b7d422e215104) |
| [v30 · XOR и AND](experiments/v30/README.md) | Повторили синтез со свободным выбором между XOR и AND. | [7691a36](https://github.com/levkovalenko/TernaryCircuits/commit/7691a362f1164cff808bf6b1475ebdf00e322ce2) |
| [v31 · Точный минимум LUT3](experiments/v31/README.md) | Доказали минимум для счётчиков полного словаря, проверили машинный код и скорость полной модели. | [ea47a8a](https://github.com/levkovalenko/TernaryCircuits/commit/ea47a8aaae75a372c5febdde6dddf71c3befcbe8) |
| [v32 · Время жизни узлов](experiments/v32/README.md) | Проверили освобождение ячеек после последнего чтения и обход с пересчётом. | [dc8e672](https://github.com/levkovalenko/TernaryCircuits/commit/dc8e6720de5a88a4a7c84032e673bd6f62dc4a31) |
| [v58 · Внешний контроль](experiments/v58/README.md) | Штатный Prism ML и три оптимизации, 1000 токенов на входе и пять серий генерации. | [8a3fee0](https://github.com/levkovalenko/TernaryCircuits/commit/8a3fee0b1bf71307143d5ed46a9403ae523c130c) |
| [v57 · Декодирование](experiments/v57/README.md) | Основание 87 убирает векторный сдвиг при том же объёме представления. | [ecaaba3](https://github.com/levkovalenko/TernaryCircuits/commit/ecaaba33d0b60d09cc8a9d20a78b69c1af91e4fd) |
| [v56 · Словари](experiments/v56/README.md) | Окно 4 дало минимум среди восьми вариантов на 321 фрагменте. | [859c288](https://github.com/levkovalenko/TernaryCircuits/commit/859c288712e9a13f2998b8151c3367650be47ee6) |
| [v55 · Диаграммы решений](experiments/v55/README.md) | Компиляция в точные суммы с учётом адресов входов. | [e62950f](https://github.com/levkovalenko/TernaryCircuits/commit/e62950f93576c26a5056969ea9e32d98422f59d5) |
| [v54 · Гиперграф](experiments/v54/README.md) | Совместный поиск знаковых пар на 64 строках сократил число сложений на 55,07% относительно прямой суммы. | [fb26fdf](https://github.com/levkovalenko/TernaryCircuits/commit/fb26fdfcf774ac2d7abf1498f5d830b0050cb59b) |
| [v53 · Группы выходов](experiments/v53/README.md) | Сравнение классов столбцов на выборке из всех 401 матрицы. | [f1fdc27](https://github.com/levkovalenko/TernaryCircuits/commit/f1fdc27e10533737f5111ae537d54a2a9861cb6e) |
| [v52 · Границы](experiments/v52/README.md) | Ёмкость кодов и ограниченная модель общих сумм. | [ee82582](https://github.com/levkovalenko/TernaryCircuits/commit/ee82582c05f280f00c238d1dd854e06c45197c0d) |
| [v51 · Разности](experiments/v51/README.md) | 64 шага генерации, сравнение эффективных значений Q8 на всех входах. | [c5728de](https://github.com/levkovalenko/TernaryCircuits/commit/c5728de50d9dcd64e81a0ebb85db2f68ee7face2) |
| [v50 · Общие суммы](experiments/v50/README.md) | 80 пар проекций, подсчёт сложений и проверка SIMD-ядра. | [4f374b2](https://github.com/levkovalenko/TernaryCircuits/commit/4f374b22701362c442b2d87529997ec73c05c77b) |
| [v49 · Две цифры по основанию 81](experiments/v49/README.md) | Новый путь на 5,60 ГБ. Полная модель и контроль трёх раскладок. | [f279c5c](https://github.com/levkovalenko/TernaryCircuits/commit/f279c5cc0f5b727766245214810fee33b7ec7f62) |
| [v48 · Профиль](experiments/v48/README.md) | Замеры отдельных матриц и запись входов при генерации. | [c7767fa](https://github.com/levkovalenko/TernaryCircuits/commit/c7767fa5f48ffbd054c12b033511d76f09d58fbf) |
| [v47 · Однотокенные ядра](experiments/v47/README.md) | Сравнение на общем состоянии, контроль объёма чтения и проверка связки v46 с v42. | [bcddbfb](https://github.com/levkovalenko/TernaryCircuits/commit/bcddbfbc7bf15016acc767176b7ceb8612b55626) |
| [v46 · Блоки от 8 до 128](experiments/v46/README.md) | Повторное использование масок и загрузка активаций в VPDPBUSD на 1024 токенах. | [c919a46](https://github.com/levkovalenko/TernaryCircuits/commit/c919a46102349c180cec16805943671661999a6b) |
| [v45 · Контекст 1024](experiments/v45/README.md) | Полная модель, реальный текст, 16 шагов жадной генерации, три прохода на каждую из трёх версий. | [5717d3b](https://github.com/levkovalenko/TernaryCircuits/commit/5717d3b69372d26c992b3605b575f73258eeb58d) |
| [v44 · Билинейное разложение](experiments/v44/README.md) | Сравнили формулу Штрассена и прямой расчёт на парах токенов. Проверили 64 коэффициента. | [1a2d50e](https://github.com/levkovalenko/TernaryCircuits/commit/1a2d50ea1ef93472a459ba52e0dfcbbb42b54863) |
| [v43 · Совместное преобразование](experiments/v43/README.md) | Измерили, как часто преобразованные активации помещаются в int8 и сколько стоит проверка диапазона. | [782c11e](https://github.com/levkovalenko/TernaryCircuits/commit/782c11e7f64f0a9023872d8c2b60b6735aa1dd45) |
| [v42 · Семибитные адреса](experiments/v42/README.md) | Проверили упаковку восьми четвёрок в 56 бит и раскрытие через VBMI перед VNNI. | [8aef8ea](https://github.com/levkovalenko/TernaryCircuits/commit/8aef8ea5063107ba5d084a54d18f8acd333b7f5b) |
| [v41 · Размер блока и длина входа](experiments/v41/README.md) | Проверили префиксы 8–128 токенов, шесть размеров блока на FFN и три на полной сети. | [029a0fd](https://github.com/levkovalenko/TernaryCircuits/commit/029a0fd0f57a55581dbe2b44959171aa76164825) |
| [v40 · План под бюджет памяти](experiments/v40/README.md) | Калибровка пяти ядер на восьми формах, независимая проверка планов и прогоны полной сети при трёх бюджетах. | [ecea9b3](https://github.com/levkovalenko/TernaryCircuits/commit/ecea9b3d688425426c4e3550b4708f7c15f7d3e2) |
| [v39 · Компактные веса и VNNI](experiments/v39/README.md) | Раскрыли 13-битные восьмёрки в регистры VNNI. На prefill одна распаковка обслуживает пять токенов. | [3de0ee6](https://github.com/levkovalenko/TernaryCircuits/commit/3de0ee64718afec0d623baebd210f31d1de8bb8e) |
| [v38 · Совместный синтез для троек](experiments/v38/README.md) | Получили 14 трёхвходовых функций для построения таблиц v35. Устойчивого ускорения в трёх парах нет. | [c838004](https://github.com/levkovalenko/TernaryCircuits/commit/c83800413371ac2d32858df47955437da8c95fae) |
| [v37 · VNNI и компактные FFN](experiments/v37/README.md) | В 5,997 ГБ объединили 209 матриц VNNI и 192 fast35. Проверили полную сеть и повторили контроль VNNI. | [e1e3aaa](https://github.com/levkovalenko/TernaryCircuits/commit/e1e3aaa59d6cdabf96b2b07e3ff79c39fdbcdf02) |
| [v36 · Частоты восьмёрок](experiments/v36/README.md) | Пересчитали 3,20 млрд восьмёрок. Оценили длину кодов и охват частых комбинаций. | [aeae43f](https://github.com/levkovalenko/TernaryCircuits/commit/aeae43fbd6155c460f47f4f297f851fa427338b3) |
| [v35 · Адреса 3+2+3](experiments/v35/README.md) | Заменили большой словарь тремя короткими при 13 битах на восьмёрку. Проверили полную сеть и отдельный FFN. | [655f426](https://github.com/levkovalenko/TernaryCircuits/commit/655f426eb36df8fc7455285084428f7952c09fbe) |
| [v34 · Разбиения восьмёрки](experiments/v34/README.md) | Перебрали 22 разбиения. Сопоставили 3+3+2 и 4+4 при одинаковом хранении весов. | [16958ad](https://github.com/levkovalenko/TernaryCircuits/commit/16958ade93ffb45abe152326b7538adf1a3cc41a) |
| [v33 · Словари из четырёх тритов](experiments/v33/README.md) | Сохранили формат весов и заменили gather на векторные перестановки. Проверили полную сеть. | [359ecc2](https://github.com/levkovalenko/TernaryCircuits/commit/359ecc250b9a3fb59d69c3ad8d8aa2f7cc679bab) |

Отдельно зафиксированы [библиотека v3](https://github.com/levkovalenko/TernaryCircuits/commit/3313065c3d7204589e2f5d1417c5fe0949eb5c4b), [данные для тестов](https://github.com/levkovalenko/TernaryCircuits/commit/e9815bd75ffb96e5dd1be8bb88ab92f0af5062ee) и [восстановление с проверками](https://github.com/levkovalenko/TernaryCircuits/commit/6d859721f4c5e3e1f245992340ce997fdd554a56). Для запуска берите текущую ветку `master`. Исходные README описывают раскладку файлов внутри архивов.

## Как проверять результаты

Для сводок по сохранённым CSV используйте Python 3.11+. Для v53–v56 и v58 нужен также NumPy. Команды выполняются из корня репозитория.

```bash
bash experiments/v58/verify.sh
for v in 53 54 55 56; do bash "experiments/v$v/verify.sh"; done
bash experiments/v52/verify.sh
bash experiments/v47/verify.sh
python3 experiments/v45/report.py
python3 experiments/v44/algebra.py
python3 experiments/v44/report.py
python3 experiments/v43/identity.py
python3 experiments/v42/report.py
python3 experiments/v42/report.py --plain
python3 experiments/v41/tuned.py --seven
python3 experiments/v41/report.py
python3 experiments/v41/sweep.py
python3 experiments/v41/tuned.py
python3 experiments/v40/solve.py
python3 experiments/v40/stability.py
python3 experiments/v40/report.py
python3 experiments/v40/report.py --controls
python3 experiments/v40/compare.py
python3 experiments/v39/report.py
python3 experiments/v38/synth.py
python3 experiments/v38/report.py
python3 experiments/v37/report.py
python3 experiments/v37/report.py repeat
python3 experiments/v37/diagnostics.py
python3 experiments/v36/report.py
python3 experiments/v35/report.py fields
python3 experiments/v35/report.py radix
python3 experiments/v35/summary.py
python3 experiments/v35/summary.py long
python3 experiments/v34/partition.py
python3 experiments/v33/report.py
python3 experiments/v33/io.py
python3 experiments/v32/summary.py
python3 experiments/v31/report.py
python3 experiments/v31/compare.py
python3 experiments/v28/census.py
python3 experiments/v27/report.py
python3 experiments/v26/report.py
python3 experiments/v25/report.py
python3 experiments/v24/analyze.py
python3 experiments/v23/report.py
python3 experiments/v23/extremes.py
python3 experiments/v23/diagnostics.py
python3 experiments/v22/report.py
python3 experiments/v22/pressure.py
python3 experiments/v22/paired.py
python3 experiments/v21/schedule.py
python3 experiments/v20/audit.py
python3 experiments/v19/report.py
python3 experiments/v18/plans.py
python3 experiments/v17/report.py
python3 experiments/v17/partition.py
python3 experiments/v17/paired.py
python3 experiments/v16/summary.py
python3 experiments/v15/audit_tables.py
python3 experiments/v15/tradeoff.py
python3 experiments/v14/summary.py
python3 experiments/v13/summary.py
python3 experiments/v12/summary.py
python3 experiments/v11/summary.py
python3 experiments/v10/summary.py
python3 experiments/v9/check.py
python3 experiments/v8/summary.py
python3 experiments/v7/summary.py
(cd experiments/v6 && python3 summary.py)
(cd experiments/v4 && python3 summary.py out)
```

Для восстановления всех семи наборов данных и запуска тестов нужны NumPy 2.3.5, Bash, GNU diffutils и компилятор C++20. Проверено с Python 3.12 и GCC 14.2 на Linux. После установки зависимостей доступ к сети не требуется.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r experiments/v6/requirements.txt
bash tools/check.sh
```

На совместимом Linux x86-64 с AVX-512 BW, DQ, VL и VNNI запустите `NATIVE=1 bash tools/check.sh` для проверки сохранённой библиотеки v3. [Журнал переноса и проверочный запуск v4](validation/README.md)

Для восстановления без запуска тестов выполните `python3 tools/restore.py`. Скрипт распакует ассемблер и планы, соберёт ELF из частей, прочитает его как данные и восстановит входы. Проверяются SHA-256 всех 739 файлов из исходных наборов. При несовпадении скрипт остановится и сохранит изменённый файл. [Контрольные суммы исходных ZIP](archives.sha256) приведены для сопоставления с ранее выданными архивами. В Git сохранено их содержимое с повторным использованием одинаковых данных.

### Повторение экспериментов

Запускайте поиск и измерения в отдельной копии после восстановления. Исторические скрипты могут заменять CSV, планы и журналы в своих каталогах.

| Цель | Команда из корня |
|---|---|
| Проверить 89 128 960 коэффициентов и масштабы gate | `(cd experiments/v1 && python3 verify.py)` |
| Сгенерировать и измерить код gate | `bash experiments/v2/reproduce.sh` |
| Пересобрать библиотеку и измерить C ABI | `(cd experiments/v3 && python3 prepare.py && bash compile_lib.sh && bash abi.sh)` |
| Сравнить плотные ядра с v3 | После подготовки v3 выполнить `uv pip install threadpoolctl==3.6.0`, затем `cp experiments/dense/dense* experiments/v3/ && bash experiments/v3/dense.sh`. Нужен также AVX-512 BF16. |
| Повторить предварительное сравнение | После подготовки v3 выполнить `bash experiments/prism/run.sh` |
| Измерить MLP на одном потоке | `(cd experiments/v4 && chmod +x layer screen fp ablate && bash reproduce.sh)` |
| Повторить алгебраический поиск для блока 0 | `JOBS=2 bash experiments/v5/run.sh` или `JOBS=2 bash experiments/v6/run.sh` |
| Сравнить повторное использование сумм в v7 | `JOBS=3 bash experiments/v7/run.sh` для блока 0. Добавьте `HOLDOUT=1` для пересчёта двух других блоков. |
| Повторить поиск с обменами в v8 | `JOBS=3 bash experiments/v8/run.sh` для блока 0, с `HOLDOUT=1` для всех трёх блоков. |
| Проверить условия смены базиса в v9 | `HOLDOUT=1 JOBS=3 bash experiments/v9/run.sh` для всех трёх блоков. Нужны заголовки и библиотеки GMP и GMP C++. |
| Повторить поиск с избыточным словарём в v10 | `JOBS=3 bash experiments/v10/run.sh` для блока 0. Для остальных блоков добавьте `HOLDOUT=1`. |
| Измерить пик и пересчёты v11 | `HOLDOUT=1 JOBS=3 bash experiments/v11/run.sh` с libmetis.so.5 |
| Сравнить веса и контрольные матрицы v12 | `HOLDOUT=1 JOBS=3 bash experiments/v12/run.sh` |
| Сравнить множества базисов и словари v13 | `HOLDOUT=1 JOBS=4 bash experiments/v13/run.sh` |
| Сравнить деревья и гибридные схемы v14 | `HOLDOUT=1 JOBS=3 bash experiments/v14/run.sh` |
| Построить и проверить разреженные множители v15 | `HOLDOUT=1 JOBS=3 bash experiments/v15/run.sh` |
| Пересчитать границы и сжатие v16 после v15 | `HOLDOUT=1 JOBS=3 bash experiments/v16/run.sh` с [зависимостями v16](experiments/v16/README.md) |
| Скомпилировать полную сеть и сравнить CPU-ядра v17 | [Сборка, загрузка GGUF и запуск](experiments/v17/README.md#воспроизведение) |
| Проверить трёхблочный эксперимент v18 | [Данные и пересчёт](experiments/v18/README.md#проверка) |
| Заново проверить блоки 31 и 63 в v6 | `HOLDOUT=1 JOBS=2 bash experiments/v6/run.sh` скачает шесть дополнительных диапазонов GGUF. [Результаты уже доступны](experiments/v6/out/holdout.csv). |

## Что считается операцией

Для каждого блока ширины 128 ищем схему для отображения $x \mapsto Wx$, где $W \in \{-1,0,1\}^{m\times128}$. Узел вычисляет $\pm a \pm b$ из уже доступных значений. Ноль, изменение знака и повторное использование бесплатны в этой модели стоимости. Например, если две строки уже вычислили $a+b$ и $c-b$, то для получения $a+c$ достаточно сложить их результаты. Поиск учитывает доступность этих сумм, конфликты и глубину.

Счётчик в v5–v8 и v10–v15 охватывает тернарную часть. Применение масштабов, суммирование по группам, преобразования Адамара и нелинейность учитываются отдельно. Точность целочисленного графа проверяется на базисных входах. Порядок вычислений с плавающей точкой может влиять на округление.

## Происхождение данных

Created using Bonsai by Prism ML. [Зафиксированная ревизия PTQ1_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf) · [Форк llama.cpp](https://github.com/PrismML-Eng/llama.cpp/tree/d9963a723f05424ff5608f6484d07d3b9f70c1c1).

В репозитории есть графы, скомпилированные селекторы gate и up, тестовые данные down и знаки преобразования для MLP блока 0. Полной модели здесь нет. Уведомления и лицензии исходных компонентов сохранены в каталогах [upstream](experiments/v4/upstream). См. также [проверку источника и смещений GGUF](experiments/v4/fetch.py).
