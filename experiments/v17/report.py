"""Recompute all reported numbers from the checked-in CSV files."""
import csv
from statistics import median
from graphs import report, OUT

MODES = ("stock", "pq", "circuit", "vnni")


def read(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def performance():
    inputs = None
    samples = {}
    speed = {}
    for trial in (*MODES,"reverse-vnni","reverse-pq"):
        mode = trial.removeprefix("reverse-")
        rows = read(trial)
        assert all(r["threads"]=="1" and r["mode"]==mode and float(r["seconds"])>0 for r in rows)
        assert [(int(r["run"]),int(r["pos"])) for r in rows] == [
            (i,j) for i in range(-1,3) for j in range(2 if i<0 else 7)]
        assert all(int(r["count"])==(5 if r["pos"]=="0" else 1) for r in rows)
        ids = [r["input"] for r in rows]
        if inputs is None:
            inputs = ids
        assert inputs == ids
        samples[trial] = {(r["run"],r["pos"]):r["top"] for r in rows}
        if trial != mode:
            assert samples[trial] == samples[mode]
        pp, tg = [], []
        for i in range(3):
            run = [r for r in rows if int(r["run"])==i]
            pp.append(float(run[0]["seconds"]))
            tg.append(sum(float(r["seconds"]) for r in run[1:])/6)
        speed[trial] = 1/median(tg)
        print(f"{trial:12} prompt_s={median(pp):.5f} pp_tps={5/median(pp):.4f} "
              f"decode_ms={1000*median(tg):.3f} tg_tps={speed[trial]:.5f} "
              f"range={1/max(tg):.5f}..{1/min(tg):.5f} "
              f"relative_to_stock={speed[trial]/speed['stock']:.4f}")
    for prefix in ("", "reverse-"):
        print(f"{prefix}vnni vs pq = {speed[prefix+'vnni']/speed[prefix+'pq']:.4f}")
    print("Load seconds (includes conversion and circuit verification where applicable):",
          {r['mode']:r['seconds'] for r in read('load')})
    pairs = {}
    for r in read("logits"):
        x,y = r["baseline"],r["variant"]
        assert samples[x]["0",r["pos"]]==r["top_base"]
        assert samples[y]["0",r["pos"]]==r["top_variant"]
        pairs.setdefault((x,y),[]).append(r)
    assert set(pairs)=={("stock", "pq"), ("stock","vnni"), ("stock","circuit"),
                        ("pq","vnni"), ("vnni","circuit")}
    assert all(float(r["max_abs"]) == 0 for r in pairs["vnni","circuit"])
    for (x,y),rows in pairs.items():
        assert [int(r["pos"]) for r in rows] == list(range(7))
        print(f"{x} vs {y}: top1={sum(r['top_base']==r['top_variant'] for r in rows)}/7 "
              f"worst_cos={min(float(r['cosine']) for r in rows):.7f} "
              f"max_abs={max(float(r['max_abs']) for r in rows):.7f}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    report()
    performance()
