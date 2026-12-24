"""Decompose the slowest vs fastest pass without attributing all residuals to memory."""
from report import records, MODES


def extremes(rows,modes=MODES):
    print("mode phase fast->slow wall_tps_pair active_tps_pair delta_wall_s delta_steal_s delta_busy_s residual_s")
    for mode in modes:
        for stage in ("prefill","decode"):
            ordered=sorted((r for r in rows if r["mode"]==mode and r["stage"]==stage),
                           key=lambda r:r["wall"])
            fast,slow=ordered[0],ordered[-1]
            def delta(key):
                return slow[key]-fast[key]
            def pair(key):
                return f"{fast[key]:.4f}->{slow[key]:.4f}"
            def label(r):
                return f"{r['series']}.{r['run']}"
            diff=[delta(k) for k in ("wall","steal","busy")]
            other=diff[0]-diff[1]-diff[2]
            print(mode,stage,f"{label(fast)}->{label(slow)}",pair("wall_tps"),pair("active_tps"),
                  *(f"{v:.4f}" for v in [*diff,other]))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    extremes(list(records()))
