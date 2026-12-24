"""Pack full v10 selectors into unions of 128-dimensional bases."""
import argparse
import csv
import ctypes as ct
from functools import lru_cache
import hashlib
import multiprocessing as mp
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CACHE = HERE.parent / "v11/cache"


@lru_cache
def library():
    p = ct.CDLL(str(HERE/"basis_pack.so")).pack
    int32 = np.ctypeslib.ndpointer("i4",flags="C_CONTIGUOUS")
    uint64 = np.ctypeslib.ndpointer("u8",flags="C_CONTIGUOUS")
    p.argtypes = [ct.c_int]*3+[int32,int32,ct.c_int,int32,uint64]
    p.restype = ct.c_int
    return p


def pack(pairs,sel,window=8):
    if pairs.ndim!=2 or pairs.shape[1]!=2 or sel.ndim!=2:
        raise ValueError("Invalid input shape")
    labels = np.zeros(len(sel),dtype="i4")
    forms = np.zeros((129+len(pairs),2),dtype="u8")
    n = library()(*sel.shape,len(pairs),pairs,sel,window,labels,forms)
    if n<0:
        raise ValueError(f"Bad input ({n})" if n>-5 else f"Dependent row {-5-n}")
    assert n==labels.max()+1
    return labels,forms


def records(holdout):
    name = "holdout" if holdout else "block0"
    with (HERE.parent/f"v10/out/{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["level"]=="2"]


def trial(ref):
    b,k,g = int(ref["block"]),ref["kind"],int(ref["group"])
    with np.load(CACHE/f"{b}-{k}-{g:03d}.npz") as data:
        assert data["sha"].item()==ref["plan_sha256"]
        sel,pairs = data["selector"],data["pairs"]
        lengths = data["lengths"]
    labels,forms = pack(pairs,sel)
    m = len(sel)
    terms = np.count_nonzero(sel)
    counts = np.bincount(labels,weights=np.count_nonzero(sel,axis=1))
    assert 0<counts.min()<=counts.max()<=128
    assert terms-m+len(pairs)==int(ref["ops"])
    ids = np.unique(abs(sel))
    used = forms[ids[ids!=0]]
    distinct = len(np.unique(used.view("V16")))
    # Distinct absolute values on one test input certify distinct signed forms.
    # Collisions can only weaken this lower bound. At most 7 binary layers.
    probe = np.zeros(129+len(pairs),dtype="i8")
    probe[1:129] = np.random.default_rng(42).integers(-2**50,2**50,128,dtype="i8")
    assert len(lengths)<=7 and sum(lengths)==len(pairs)
    start = 129
    for layer in np.split(pairs,np.cumsum(lengths)[:-1]):
        if len(layer):
            assert abs(layer).max()<start
            a,c = layer.T
            probe[start:start+len(layer)] = probe[abs(a)]*np.sign(a)+probe[abs(c)]*np.sign(c)
        start += len(layer)
    projections = len(np.unique(abs(probe[ids[ids!=0]])))
    if (b,k,g)==(0,"pair",0):
        np.save(OUT/"labels.npy",labels.astype("<u2"))
    digest = hashlib.sha256(labels.astype("<u2").tobytes()).hexdigest()
    return (b,k,g,m,len(pairs),terms,ref["ops"],distinct,projections,len(counts),
            np.bincount(labels).max(),digest)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    path = OUT/("holdout.csv" if args.holdout else "block0.csv")
    with mp.Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group rows built terms ops distinct_parities projections bases max_rows labels_sha256".split())
        for row in pool.imap(trial,records(args.holdout)):
            writer.writerow(row)
            f.flush()
    path.with_suffix(".tmp").replace(path)
