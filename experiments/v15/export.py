"""Materialize factors and verify their product on all 128 columns of W."""
from contextlib import chdir
import argparse
import csv
import multiprocessing as mp
import numpy as np
from inputs import OUT,OLD,c,refs,matrix
from factor import load,ops
from second import read,resultpath
from product import compile_product,audit,digest

FIELDS=("block kind group height baseline baseline_merged baseline_dead raw merged dead "
        "ops depth over7 stages widths nnz sha256").split()


def trial(key):
    w=matrix(raw,key)
    inp=np.eye(128,dtype="i4")
    start=load(key,key in changed)
    _,m0,d0=compile_product(start)
    base=ops(*start[:2])
    rows=[]
    for h in (7,8):
        s=read(resultpath(key,h))
        raw_count=ops(*s[:2])
        factors,merged,dead=compile_product(s)
        y,cost,depth,over=audit(factors,inp)
        np.testing.assert_array_equal(y,w)
        assert cost==raw_count-merged-dead and depth<=h and cost<=base
        widths=" ".join(str(len(v)) for v in factors)
        nonzeros=sum(np.count_nonzero(v) for v in factors)
        rows.append((*key,h,base,m0,d0,raw_count,merged,dead,cost,depth,over,
                     len(factors),widths,nonzeros,digest(factors)))
        if key==(0,"down",0):
            np.savez_compressed(OUT/f"down-h{h}.npz",**{f"f{i}":a for i,a in enumerate(factors)})
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    with chdir(OLD):
        raw=c.base.load_all() if args.holdout else {0:c.base.tensors()}
    old,changed=refs(args.holdout)
    path=OUT/("product-holdout.csv" if args.holdout else "product-block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool,path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for i,rows in enumerate(pool.imap(trial,old),1):
            writer.writerows(rows)
            f.flush()
            if i%10==0 or i==len(old):
                print(i,len(old),rows[-1][:12],flush=True)
    path.with_suffix(".tmp").replace(path)
