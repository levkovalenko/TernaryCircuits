"""Costed overcomplete residual dictionary on top of the selected v8 plan."""
import argparse
import copy
import csv
import ctypes as ct
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "v6"
V8 = HERE.parent / "v8"
sys.path.insert(0, str(V8))
from build import chunks, prefix, finish
from discover import problem
from greedy import greedy
from holdout import load_all
from prepare import tensors
from synth import certify
import experiment as v8


def propose(w, p, state, level=2):
    _, x, depth, refs, caps, free, _ = state
    powers = 5 ** np.arange(8, dtype="i4")
    codes = chunks(w, p).astype("i4") @ powers
    slack = 128 - np.where(x != 0, 1 << depth, 0).sum(axis=1)
    masks = free @ (1 << np.arange(len(p),dtype="i4"))
    args = [np.ascontiguousarray(a, dtype="i4") for a in (codes, refs, caps, slack, masks)]
    out = np.empty((codes.size // 5, 10), dtype="i4")
    f = ct.CDLL(str(HERE / "residual.so")).extend
    ptr = np.ctypeslib.ndpointer(dtype="i4", flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int, ct.c_int, *([ptr]*5), ct.c_int, ptr, ct.c_int]
    f.restype = ct.c_int
    n = f(*codes.shape, *args, level, out, len(out))
    if n < 0:
        raise ValueError(f"Bad plan ({n})")
    return out[:n].copy()


def levels(dag):
    h = np.zeros(dag.next, dtype="i4")
    start = 129
    for layer in dag.layers:
        h[start:start+len(layer)] = 1 + h[abs(layer)].max(axis=1)
        start += len(layer)
    return h


def construct(state, plan):
    base, x, _, refs, _, free, expected = state
    dag = copy.copy(base)
    dag.layers = list(base.layers)
    x = x.copy()
    r,i,j,k,t,s,d,a,u,v = plan.T
    assert np.all((r!=t)&(i!=j)&(i!=k)&(j!=k))
    slots = np.concatenate([r*free.shape[1]+z for z in (i,j,k)] +
                           [t*free.shape[1]+z for z in (j,k)])
    assert np.unique(slots).size == slots.size and np.all(free.ravel()[slots])
    assert np.all(refs[r,k] == s*refs[t,k])
    assert np.all(np.abs(s)==1) and np.all(np.sign(d)==np.sign(a))
    dag.residual_start = dag.next - 129 - dag.dictionary
    _, keep, idx = np.unique(np.column_stack([j,abs(d)]), axis=0,
                             return_index=True, return_inverse=True)
    assert np.array_equal(u[keep][idx],u) and np.array_equal(v[keep][idx],v)
    res = dag.add(u[keep],v[keep])
    paid = dag.next - 129 - dag.dictionary - dag.residual_start
    _, first, ids, counts = np.unique(abs(a), return_index=True,
                                       return_inverse=True, return_counts=True)
    assert np.all(counts>=2)
    anchors = np.sign(a)*refs[r,i]
    assert np.array_equal(anchors[first][ids], anchors)
    assert np.array_equal(idx[first][ids], idx)
    atom = dag.add(anchors[first],res[idx[first]])
    pairs = dag.add(refs[t,k], refs[t,j])
    x[t,k], x[t,j] = pairs, 0
    x[r,i], x[r,j], x[r,k] = np.sign(a)*atom[ids], 0, s*pairs
    h = levels(dag)
    depth = np.where(x != 0,h[abs(x)],8)
    saving = len(plan)-len(atom)-paid
    assert saving>=0
    dag.selector = x.copy()
    dag.dictionary_layers = len(dag.layers)
    dag = finish(dag,x,depth,expected-saving,paid)
    return dag, len(atom), paid


def table(holdout):
    best = {}
    file = "holdout.csv" if holdout else "block0.csv"
    with (V8 / "out" / file).open() as f:
        for row in csv.DictReader(f):
            key = int(row["block"]), row["kind"], int(row["group"])
            score = int(row["ops"]),int(row["live"])
            if key not in best or score < best[key][:2]:
                best[key] = (*score, v8.MODES.index(row["mode"]), row["plan_sha256"])
    return best


def base_plan(raw, item, best):
    block, kind, g = item
    w,p,pre = problem(raw,kind=="pair",g)
    if block:
        pre = greedy(w,p)
    elif kind=="down":
        with np.load(f"plus/down-{g:03d}.npz") as f:
            pre = f["pairs"]
    ops, live, mode, digest = best[item]
    plans,_ = v8.optimize(w,p,pre)
    edges = plans[mode]
    assert hashlib.sha256(edges.astype("<u2").tobytes()).hexdigest()==digest
    state = prefix(w,p,pre,edges)
    assert state[-1] == ops
    return w,p,state


def trial(item):
    block,kind,g = item
    w,p,state = base_plan(weights[block],item,best)
    result = []
    combined = propose(w,p,state,2)
    d = abs(combined[:,6])
    digit = np.zeros(len(d),dtype="i4")
    for _ in range(8):
        digit = np.maximum(digit,np.abs((d+2)%5-2))
        d = (d+2)//5
    assert np.all(d==0) and np.all(digit[1:]>=digit[:-1])
    for level in (1,2):
        plan = combined[digit<=level]
        dag,atoms,paid = construct(state,plan)
        depth = certify(dag,w)
        digest = hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest()
        result.append((*item,level,state[-1],len(plan),atoms,paid,dag.next-129,depth,
                       dag.dictionary,best[item][1],dag.live,digest))
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--holdout",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    os.chdir(OLD)
    best=table(args.holdout)
    weights=load_all() if args.holdout else {0:tensors()}
    todo=[item for item in best if not args.pilot or item[2] in (0,1)]
    path=HERE / "out" / ("holdout.csv" if args.holdout else "block0.csv")
    if args.pilot:
        for item in todo:
            print(trial(item),flush=True)
        sys.exit()
    path.parent.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group level v8 rows atoms paid ops depth dictionary live8 live plan_sha256".split())
        for group in pool.imap(trial,todo):
            writer.writerows(group)
            f.flush()
    path.with_suffix(".tmp").replace(path)
