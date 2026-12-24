"""One global tree vs independent choices of pair bases. All costs include construction."""
import argparse
from contextlib import chdir
import csv
import ctypes as ct
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"out"
OLD = HERE.parent/"v6"
sys.path.append(str(OLD))
from prepare import tensors,group,decode
from holdout import load_all

CAPS = (0,1,3,7,15,31,63,95,127,128)
FIELDS = "block kind group edges naive bound star tree local tree_edges path distinct".split()


@lru_cache
def engine():
    f=ct.CDLL(str(HERE/"grow.so")).grow
    f.argtypes=[ct.c_int,ct.c_int,np.ctypeslib.ndpointer("i1",ndim=2,flags="C_CONTIGUOUS"),
                ct.c_int,np.ctypeslib.ndpointer("i4",ndim=2,flags="C_CONTIGUOUS")]
    f.restype=ct.c_int
    return f


def grow(w,star=False,steps=128):
    if w.ndim!=2 or w.shape[1]!=128 or not np.isin(w,[-1,0,1]).all():
        raise ValueError("Expected 128 ternary columns")
    log=np.zeros((steps,4),dtype="i4")
    size=engine()(len(w),steps,w,int(star),log)
    if size<0:
        raise ValueError(f"grow: {size}")
    return log[:size]


def local_order(w):
    prod=w[:,::2]*w[:,1::2]
    hits=np.column_stack(((prod==1).sum(axis=0),(prod==-1).sum(axis=0))).ravel()
    order=np.argsort(-hits,kind="stable")
    return order,np.r_[0,np.maximum(hits[order]-1,0).cumsum()]


def bound(w,edges):
    counts=np.sort(np.count_nonzero(w,axis=0))[::-1]
    # Minimize over every permitted tree size, counting the edges actually built.
    t=np.arange(min(edges,128)+1)
    return int(np.min(t+np.maximum(0,counts.sum()-len(w)-np.r_[0,counts.cumsum()][t])))


def cost(start,plan,e):
    return int(start-np.sum(plan[:e,2]-1))


def trial(item):
    b,k,g=item
    w = group(raw[b],g) if k=="pair" else decode(raw[b]["down"][:,g,:])
    assert np.all(w.any(axis=1))
    w=np.ascontiguousarray(w,dtype="i1")
    naive=np.count_nonzero(w)-len(w)
    star=grow(w,True)
    tree=grow(w)
    order,saving=local_order(w)
    if item in [(0,"pair",0),(0,"down",0)]:
        np.savez_compressed(OUT/f"{k}.npz",star=star,tree=tree,order=order)
    out=[]
    for e in CAPS:
        p=tree[:e]
        lower=bound(w,e)
        s,t=cost(naive,star,e),cost(naive,tree,e)
        local=int(naive-saving[e])
        assert lower<=min(s,t) and local<=min(s,t)<=naive
        out.append((*item,e,naive,lower,s,t,local,len(p),int(p[:,3].max(initial=0)),
                    len(np.unique(p[:,1]))))
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    with chdir(OLD):
        raw=load_all() if args.holdout else {0:tensors()}
    items=[(b,k,g) for b in sorted(raw) for k,n in (("pair",40),("down",136))
           for g in range(n)]
    path=OUT/("holdout.csv" if args.holdout else "block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool,path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for data in pool.imap(trial,items):
            writer.writerows(data)
            f.flush()
    path.with_suffix(".tmp").replace(path)
