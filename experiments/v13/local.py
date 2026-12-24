"""One form per segment. A full basis is a direct sum of local bases."""
import argparse
from contextlib import chdir
import csv
from functools import lru_cache
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"v6"
OUT = HERE/"out"
sys.path.append(str(OLD))
from prepare import tensors,group,decode
from holdout import load_all


def directions(k):
    # Positive balanced ternary codes choose one representative of +/-.
    x = np.arange(1,(3**k+1)//2,dtype="i4")
    digits = []
    for _ in range(k):
        a = (x+1)%3-1
        digits.append(a)
        x = (x-a)//3
    return np.column_stack(digits)


@lru_cache
def cover(k):
    if not 1<=k<=9:
        raise ValueError(k)
    v = directions(k)
    rng = np.random.default_rng(42+k)
    ids = np.arange(len(v),dtype="i4")
    extra = -len(v)%k
    mat = rng.permutation(np.r_[ids,ids[:extra]]).reshape(-1,k)
    for _ in range(500):
        # Floating point only proposes a packing.
        bad = np.flatnonzero(abs(np.linalg.det(v[mat]))<0.5)
        if not len(bad):
            break
        pool = np.union1d(bad,rng.choice(len(mat),min(len(mat),max(3,len(bad))),replace=False))
        mat[pool] = rng.permutation(mat[pool].ravel()).reshape(-1,k)
    else:
        raise ArithmeticError(f"Cannot cover width {k}")
    check_cover(k,mat)
    return mat


def check_cover(k,mat):
    v = directions(k)
    np.testing.assert_array_equal(np.unique(mat),np.arange(len(v)))
    assert mat.shape==((len(v)+k-1)//k,k)
    # Verify an integer right inverse up to nonzero scale, with safe int64 bounds.
    a = v[mat].astype("i8")
    d = np.rint(np.linalg.det(a)).astype("i8")
    adj = np.rint(np.linalg.inv(a)*d[:,None,None]).astype("i8")
    assert np.all(d!=0) and np.all(abs(adj)<10**9)
    np.testing.assert_array_equal(a@adj,d[:,None,None]*np.eye(k,dtype="i8"))


@lru_cache
def mapping(k):
    mat = cover(k)
    # Duplicate padding is assigned to its first occurrence.
    inv = np.full((3**k+1)//2,mat.size,dtype="i4")
    np.minimum.at(inv,mat.ravel()+1,np.arange(mat.size))
    inv[0]=0
    return inv, directions(k)[mat.ravel()]


def widths(k):
    n = (128+k-1)//k
    lo,r = divmod(128,n)
    return (lo,)*(n-r)+(lo+1,)*r


def measure(w,k):
    parts = widths(k)
    labels = []
    built = terms = offset = 0
    for width in sorted(set(parts)):
        n = parts.count(width)
        x = w[:,offset:offset+n*width].reshape(len(w),n,width)
        offset += n*width
        code = x@(3**np.arange(width,dtype="i4"))
        inv,atoms = mapping(width)
        ids = inv[abs(code)]
        # Each signed coordinate belongs to the selected local basis.
        assert np.array_equal(atoms[ids]*np.sign(code)[...,None],x)
        labels.append((ids//width).astype("<u2"))
        terms += np.count_nonzero(code)
        built += n*((3**width-1)//2-width)
    assert offset==128 and np.all(w.any(axis=1))
    # One deterministic completion for zero pieces. Count distinct full bases.
    labels = np.ascontiguousarray(np.column_stack(labels))
    joint = len(np.unique(labels.view(f"V{labels.strides[0]}")))
    return len(parts),built,terms,built+terms-len(w),joint


def trial(item):
    b,kind,g=item
    w = group(raw[b],g) if kind=="pair" else decode(raw[b]["down"][:,g,:])
    return [(*item,len(w),k,*measure(w,k)) for k in range(1,10)]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    with chdir(OLD):
        raw = load_all() if args.holdout else {0:tensors()}
    mats = {f"k{k}":cover(k) for k in range(1,10)}
    if not args.holdout:
        np.savez_compressed(OUT/"covers.npz",**mats)
    todo = [(b,k,g) for b in sorted(raw) for k,n in (("pair",40),("down",136))
            for g in range(n)]
    path = OUT/("local-holdout.csv" if args.holdout else "local-block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool, path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group rows width parts built terms ops joint".split())
        for data in pool.imap(trial,todo):
            writer.writerows(data)
            f.flush()
    path.with_suffix(".tmp").replace(path)
