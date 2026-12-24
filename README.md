# TernaryCircuits

Можно ли скомпилировать фиксированные веса тернарной нейросети в короткую программу из сложений и вычитаний? На матрицах **Ternary Bonsai 2.5 27B** мы проверяем, какие промежуточные суммы можно вычислить один раз для нескольких выходов, как сохранить точность и когда такая программа выигрывает у компактного ядра на CPU.

## Что удалось установить

**Лучший найденный граф для блока 0** содержит **35 678 955** бинарных сложений и вычитаний при минимальной максимальной глубине 7. В [v12](experiments/v12/README.md) проверили альтернативные планы для 12 из 176 групп и улучшили две группы относительно [v10](experiments/v10/README.md). Глобальный минимум числа операций остаётся открытым. [Сводка](experiments/v12/out/summary.txt) · [Пример факторизации v10](experiments/v10/out/example.npz)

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

**Граница применимости смены базиса.** В [v9](experiments/v9/README.md) показано, что внутри каждой из 648 проверенных групп gate, up и down обратимая замена входного базиса с сохранением тернарности допускает только перестановки и смены знаков. Здесь gate и up проверяются по отдельности. Результат оставляет открытым поиск избыточных словарей и схем с нетернарными промежуточными коэффициентами. [Проверка по группам](experiments/v9/out/summary.txt)

**Проверка на CPU.** На одном потоке AMD EPYC 9V74 при batch = 1 медиана времени MLP блока 0 составила **6,25 мс** против **12,42 мс** у графа на операциях форка Prism ML. Это результат ядра v4 на синтетических активациях, 180 пар измерений. Эти замеры не позволяют оценить скорость графов v6–v8, v10–v12 или генерации всей модели. [Условия и точность](experiments/v4/README.md) · [Исходные измерения](experiments/v4/out)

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

Отдельно зафиксированы [библиотека v3](https://github.com/levkovalenko/TernaryCircuits/commit/3313065c3d7204589e2f5d1417c5fe0949eb5c4b), [данные для тестов](https://github.com/levkovalenko/TernaryCircuits/commit/e9815bd75ffb96e5dd1be8bb88ab92f0af5062ee) и [восстановление с проверками](https://github.com/levkovalenko/TernaryCircuits/commit/6d859721f4c5e3e1f245992340ce997fdd554a56). Для запуска берите текущую ветку `master`. Исходные README описывают раскладку файлов внутри архивов.

## Как проверять результаты

Для сводок по сохранённым CSV достаточно Python 3.11+ и стандартной библиотеки. Команды выполняются из корня репозитория.

```bash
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
| Заново проверить блоки 31 и 63 в v6 | `HOLDOUT=1 JOBS=2 bash experiments/v6/run.sh` скачает шесть дополнительных диапазонов GGUF. [Результаты уже доступны](experiments/v6/out/holdout.csv). |

## Что считается операцией

Для каждого блока ширины 128 ищем схему для отображения $x \mapsto Wx$, где $W \in \{-1,0,1\}^{m\times128}$. Узел вычисляет $\pm a \pm b$ из уже доступных значений. Ноль, изменение знака и повторное использование бесплатны в этой модели стоимости. Например, если две строки уже вычислили $a+b$ и $c-b$, то для получения $a+c$ достаточно сложить их результаты. Поиск учитывает доступность этих сумм, конфликты и глубину.

Счётчик в v5–v8 и v10–v12 охватывает тернарную часть. Применение масштабов, суммирование по группам, преобразования Адамара и нелинейность учитываются отдельно. Точность целочисленного графа проверяется на базисных входах. Порядок вычислений с плавающей точкой может влиять на округление.

## Происхождение данных

Created using Bonsai by Prism ML. [Зафиксированная ревизия PTQ1_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf) · [Форк llama.cpp](https://github.com/PrismML-Eng/llama.cpp/tree/d9963a723f05424ff5608f6484d07d3b9f70c1c1).

В репозитории есть графы, скомпилированные селекторы gate и up, тестовые данные down и знаки преобразования для MLP блока 0. Полной модели здесь нет. Уведомления и лицензии исходных компонентов сохранены в каталогах [upstream](experiments/v4/upstream). См. также [проверку источника и смещений GGUF](experiments/v4/fetch.py).
