"""Paired timings by block and shape. Keep test and smoke runs disjoint."""
import argparse
from collections import Counter, defaultdict
from statistics import median
from plans import OUT, CASES, read, write

METHODS = ("v42","q8","lut_sep","lut_once","dag_sep","dag_once")
PAIRS = (("q8","v42"),("lut_once","lut_sep"),("dag_once","dag_sep"),
         ("lut_sep","q8"),("lut_once","q8"),("dag_sep","q8"),("dag_once","q8"))


def summarize(collect):
    blocks = read(OUT/"blocks.csv")
    raw = read(OUT/"runs.csv")
    assert len(raw) == len(blocks)*2*12*6 == 2304
    timings = defaultdict(dict)
    for row in raw:
        i,n,r,s = (int(row[k]) for k in ("id","n","round","slot"))
        assert 0<=i<16 and n in (1,32) and 0<=r<12 and 0<=s<6
        m = row["method"]
        assert m==METHODS[(r+(s if r<6 else 5-s))%6]
        assert int(row["seed"])==20260817+i*10007+n*127+r
        loops = int(row["loops"])
        assert loops==(2048 if n==1 else 192)
        for clock in ("wall","thread"):
            group = timings[i,n,clock,r]
            ns = int(row[clock+"_ns"])
            assert ns>0 and m not in group
            group[m] = ns/loops
    assert len(timings)==768 and all(len(g)==6 for g in timings.values())
    speed, pairs, mem = [],[],[]
    pooled = defaultdict(list)
    for i,rec in enumerate(blocks):
        consumers = int(rec["consumers"])
        rows = 32*consumers
        for n in (1,32):
            # Logical payload and live array extents, excluding object/allocator
            # overhead, fixed-capacity padding and inputs/outputs common to all.
            for m in METHODS:
                if m in ("v42","q8"):
                    fmt, extra, cut = "v42",0,0
                elif m.startswith("lut"):
                    fmt, extra, cut = "dict",328,328
                else:
                    fmt = "separate" if m=="dag_sep" else "joint"
                    extra = int(rec[fmt+"_max_nodes"])
                    cut = int(rec["max_common"]) if m=="dag_once" else 0
                basis = extra>0
                mem.append(dict(id=i,n=n,method=m,weight_program=int(rec[fmt+"_bytes"]),
                                q8=136*n,transpose=66*n if basis else 0,
                                partials=2*4*rows*n if basis else 0,wire_buffer=extra*2*n,
                                shared_cut_inside_buffer=2*n*cut if m.endswith("_once") else 0))
            for clock in ("wall","thread"):
                rounds = [timings[i,n,clock,r] for r in range(12)]
                meta = dict(id=i,family=rec["family"],layer=rec["layer"],split=rec["split"],n=n,clock=clock)
                for m in METHODS:
                    sample = [g[m] for g in rounds]
                    speed.append(dict(**meta,method=m,median_ns=f"{median(sample):.4f}",
                                      min_ns=f"{min(sample):.4f}",max_ns=f"{max(sample):.4f}"))
                for a,b in PAIRS:
                    ratios = [g[a]/g[b] for g in rounds]
                    wins = sum(r<1 for r in ratios)
                    pairs.append(dict(**meta,target=a,base=b,median_ratio=f"{median(ratios):.6f}",
                                      min_ratio=f"{min(ratios):.6f}",max_ratio=f"{max(ratios):.6f}",wins=wins))
                    if rec["split"]=="test":
                        pooled[n,clock,a,b].append((rec["family"],median(ratios),wins))
    for filename, rows in [("memory.csv",mem),("speed.csv",speed),("pairs.csv",pairs)]:
        path = OUT/filename
        if collect:
            write(path,rows)
        assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows]
    return pooled,blocks


def fmt(value, digits=2):
    return f"{value:.{digits}f}".replace(".",",")


def report(pooled,blocks):
    print("# Сравнение исполняемых схем на 128 входных столбцах\n")
    print("Один блок даёт по 32 строки каждой из двух или трёх проекций. "
          "В таблицах только 12 контрольных блоков. В каждой ячейке приведена медиана "
          "по трём слоям для соответствующего семейства. Для слоя взята медиана 12 парных отношений времени. "
          "**Отношение меньше единицы означает выигрыш первого варианта.** "
          "Последняя колонка показывает число выигранных пар из 144.\n")
    print("[Абсолютное время и разброс по слоям](out/speed.csv) · [Все пары](out/pairs.csv) · "
          "[Исходные измерения](out/runs.csv) · [Память](out/memory.csv) · [Методика](README.md)\n")
    for n in (1,32):
        for clock,heading in (("wall","Реальное время"),("thread","Время потока")):
            print(f"## {heading}, N = {n}\n")
            print("| Время A / B | gate/up | qkv/gate | Q/K/V | K/V | Пар с A быстрее |")
            print("|---|---:|---:|---:|---:|---:|")
            for a,b in PAIRS:
                values = pooled[n,clock,a,b]
                assert Counter(r[0] for r in values)=={k:3 for k in CASES}
                cells = [fmt(median(r[1] for r in values if r[0]==k),3) for k in CASES]
                print(f"| {a} / {b} | "+" | ".join(cells)+f" | {sum(r[2] for r in values)} |")
            print()
    print("## Хранение программы и арифметика\n")
    print("Суммы по трём контрольным блокам семейства. Объём включает FP16-масштабы. "
          "Величины в байтах относятся к полезным данным, без контейнеров C++. "
          "В числе сложений DAG учтены коррекции.\n")
    print("| Группа | V42, Б | Словарь, Б | Раздельные DAG, Б | Общий DAG, Б | Сложений отдельно | Вместе | Экономия |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for family in CASES:
        subset = [r for r in blocks if r["family"]==family and r["split"]=="test"]
        values = [sum(int(r[k]) for r in subset) for k in
                  ("v42_bytes","dict_bytes","separate_bytes","joint_bytes","separate_adds","joint_adds")]
        print(f"| {family} | "+" | ".join(map(str,values))+f" | {fmt(100*(1-values[-1]/values[-2]))}% |")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect",action="store_true")
    report(*summarize(cli.parse_args().collect))
