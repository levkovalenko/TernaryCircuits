"""Upper bounds for a specific higher-coefficient extension of a frozen v8 plan."""
import argparse
import csv
import ctypes as ct
import multiprocessing as mp
import os

import numpy as np

from search_dictionary import HERE, OLD, table, base_plan, tensors, chunks


def probe(w,p,state):
    _, x, depth, refs, caps, free, _ = state
    slack = 128 - np.where(x != 0, 1 << depth, 0).sum(axis=1)
    masks = free @ (1 << np.arange(len(p),dtype="i4"))
    args = [np.ascontiguousarray(a,dtype="i4") for a in (refs,caps,slack,masks)]
    out = np.zeros((2,5), dtype="i8")
    f = ct.CDLL(str(HERE / "wide.so")).probe
    ptr = np.ctypeslib.ndpointer(dtype="i4",flags="C_CONTIGUOUS")
    f.argtypes = [ct.c_int, ct.c_int, np.ctypeslib.ndpointer(dtype="i1",flags="C_CONTIGUOUS"),
                  *([ptr]*4), np.ctypeslib.ndpointer(dtype="i8",flags="C_CONTIGUOUS")]
    f.restype = ct.c_int
    code = f(*refs.shape,chunks(w,p),*args,out)
    if code:
        raise ValueError(f"Bad probe ({code})")
    return out


def trial(item):
    result = probe(*base_plan(raw,item,best))
    return [(*item,d,*row) for d,row in enumerate(result,start=3)]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=3)
    args=parser.parse_args()
    os.chdir(OLD)
    best=table(False)
    raw=tensors()
    path=HERE / "out" / "wide.csv"
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group d hits words repeated free_residual paid_residual".split())
        for group in pool.imap(trial,list(best)):
            writer.writerows(group)
            f.flush()
    path.with_suffix(".tmp").replace(path)
