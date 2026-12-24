"""Run the published capped schedule with a free list and check actual occupancy."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "v10"))
from export import evaluate

GRAPH = HERE.parent / "v10/out/example.npz"


def run(graph, plan, x):
    pairs, sel, sizes = (graph[k] for k in ("pairs","selector","lengths"))
    order, sites = plan["order"], plan["recompute"]
    budget, permanent = int(plan["budget"]), int(plan["permanent"])
    d, paid = int(sizes[:3].sum()), int(sizes[4])
    lo = 129+d
    base = lo + int(sizes[3])
    assert permanent == 128+d+paid and graph["ops"] == plan["original"]
    assert np.array_equal(np.sort(order), np.arange(len(sel)))
    # Zero is padding. Each nonzero slot below stores one value per input vector.
    slots = np.zeros((budget+1,x.shape[1]),dtype=np.int32)
    slots[1:129] = x
    pos = np.full(len(pairs)+129,-1,dtype=np.int32)
    pos[:lo] = np.arange(lo)
    pos[base:base+paid] = np.arange(lo,lo+paid)

    def signed(ref):
        src = pos[np.abs(ref)]
        assert np.all(src>=0)
        return slots[src]*np.sign(ref)[...,None]

    offset = 129
    for layer in (0,1,2,4):
        if layer==4:
            offset = base
        stop = offset+int(sizes[layer])
        a,b = pairs[offset-129:stop-129].T
        assert np.all(np.abs([a,b]) < offset)
        slots[pos[offset:stop]] = signed(a)+signed(b)
        offset = stop

    # Release on last use or immediately before an interval chosen for eviction.
    rows,cols = np.nonzero(np.abs(sel)>=lo)
    ids = np.abs(sel[rows,cols])
    rank = np.argsort(order)
    p = np.lexsort((rank[rows],ids))
    redo = np.zeros(len(rows),dtype=bool)
    redo[sites] = True
    last = np.r_[(np.diff(ids[p])!=0) | redo[p[1:]], True]
    release = np.zeros_like(sel,dtype=bool)
    release[rows[p[last]],cols[p[last]]] = True
    free = list(range(permanent+1,budget+1))
    peak = made = 0
    y = np.empty((len(sel),x.shape[1]),dtype=np.int32)
    for r in order:
        refs = sel[r]
        missing = np.abs(refs[pos[np.abs(refs)]<0])
        if len(missing):
            a,b = pairs[missing-129].T
            targets = [free.pop() for _ in missing]
            slots[targets] = signed(a)+signed(b)
            pos[missing] = targets
            made += len(missing)
        peak = max(peak,budget-len(free))
        y[r] = signed(refs).sum(axis=0,dtype=np.int32)
        dead = np.abs(refs[release[r]])
        free.extend(pos[dead].tolist())
        pos[dead] = -1
    assert len(free)==budget-permanent
    assert peak==permanent+int(plan["peak"])
    ops = d+paid+made+np.count_nonzero(sel)-len(sel)
    assert ops==int(graph["ops"])+len(sites)
    return y, peak, ops


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    x = np.column_stack((np.eye(128,dtype="i4"),
                         np.random.default_rng(42).integers(-128,128,(128,32),dtype="i4")))
    with np.load(GRAPH) as graph, np.load(HERE / "out/example.npz") as plan:
        y, peak, ops = run(graph,plan,x)
        np.testing.assert_array_equal(y,evaluate(GRAPH,x))
        print(f"block=0 pair=0 rows={len(y)} basis=128 int8=32 peak={peak} "
              f"extra={len(plan['recompute'])} ops={ops} exact=True")
