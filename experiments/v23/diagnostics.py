"""Cross-check clock accounting and show first vs subsequent passes."""
from report import MODES, records
from statistics import median


def diagnostic(rows,modes=MODES):
    print("mode phase pass fault_counts busy_median_s steal_median_s idle_median_s vcpu_queue_sum_s")
    for mode in modes:
        for stage in ("prefill","decode"):
            for run in (0,1):
                group=[r for r in rows if (r["mode"],r["stage"],r["run"])==(mode,stage,run)]
                print(mode,stage,run,",".join(str(int(r["majflt"])) for r in group),
                      *(f"{median(r[key] for r in group):.3f}" for key in ("busy","steal","idle")),
                      f"{sum(r['queue'] for r in group):.5f}")
    print("Global totals (seconds)")
    for k in ("wall","busy","idle","irq","steal","cpu","process","queue"):
        print(k,f"{sum(r[k] for r in rows):.5f}")
    print("Max absolute per-phase clock accounting discrepancy (seconds)",
          f"{max(abs(r['wall']-sum(r[k] for k in ('busy','steal','idle','irq'))) for r in rows):.5f}")
    print("Read probe GB / thread CPU s (min, median, max)")
    for mode in modes:
        samples=[r["probe_GBs"] for r in rows if r["stage"]=="decode" and r["mode"]==mode]
        print(mode,*(f"{fn(samples):.2f}" for fn in (min,median,max)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    diagnostic(list(records()))
