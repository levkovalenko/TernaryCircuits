"""Optimistic lower bound for single-parent Hamming updates on real Bonsai weights."""
import csv
import ctypes as ct
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


@lru_cache(None)
def kernel():
    fun = ct.CDLL(str(HERE/"distances.so")).lower
    mask = np.ctypeslib.ndpointer(np.uint32, 1, flags="C_CONTIGUOUS")
    fun.argtypes = [ct.c_int,mask,mask,np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")]
    fun.restype = None
    return fun


def costs(w):
    assert w.shape[1]==32
    s,p = (np.packbits(x, axis=1, bitorder="little").view("<u4").ravel()
           for x in (w!=0, w>0))
    out = np.empty(len(w), "i4")
    kernel()(len(w),s,p,out)
    return out


@lru_cache(None)
def tensor(b, name):
    m,g = (5120,136) if name=="down" else (17408,40)
    path = HERE.parent / ("v4/"+name+".bin" if b==0 else f"v6/testdata/{b}-{name}.bin")
    assert path.stat().st_size==m*g*28
    return np.memmap(path,mode="r",dtype="u1",shape=(m,g,28))


def decode(data):
    chunks=[]
    for offset, width, n in [(0,16,5),(16,8,5),(24,2,4)]:
        q=data[:,offset:offset+width].astype("i4")
        chunks.extend(((((q*3**i)&255)*3>>8)-1) for i in range(n))
    return np.concatenate(chunks,axis=1).astype("i1")


def trial(task):
    b,kind,g=task
    names = ("gate","up") if kind=="pair" else ("down",)
    w=decode(np.vstack([tensor(b,k)[:,g] for k in names]))
    rows=[]
    for h in range(4):
        x=w[:,32*h:32*h+32]
        bound=costs(x)
        rows.append((b,kind,g,h,len(x),np.count_nonzero(x),int(bound.sum()),
                     int(bound.min()),int(bound.max()),int((bound<=5).sum())))
    return rows


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    tasks=[(b,k,g) for b in (0,31,63) for k,n in (("pair",40),("down",136))
           for g in range(n)]
    with mp.Pool(args.jobs) as pool, (HERE/"out"/"geometry.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group q8 rows nnz lower min max at_most_5".split())
        for batch in pool.imap(trial,tasks):
            writer.writerows(batch)
            f.flush()
