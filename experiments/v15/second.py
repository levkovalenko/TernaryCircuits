"""Use the first factorization as input to a second, wider search."""
import argparse
from contextlib import chdir
import csv
import multiprocessing as mp
import numpy as np
from inputs import CACHE,OUT,OLD,c,refs,matrix
from factor import extend,validate,ops
from first import savepath

FIELDS="block kind group height first two three reuse four added raw depth over7".split()


def read(path):
    with np.load(path) as z:
        return z["pairs"],z["selector"],z["lengths"].tolist(),z["perm"],z["widths"].tolist()


def resultpath(key,h):
    return CACHE/("second-"+savepath(key,h).name)


def trial(key):
    w=matrix(raw,key)
    rows=[]
    for h in (7,8):
        start=read(savepath(key,h))
        result,stat=extend(start,h,4)
        depth,count=validate(result,w,h)
        p,x,sizes,perm,widths=result
        rows.append((*key,h,ops(*start[:2]),*stat,ops(p,x),depth,count))
        np.savez(resultpath(key,h),pairs=p,selector=x,lengths=sizes,perm=perm,widths=widths)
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
    old,_=refs(args.holdout)
    path=OUT/("second-holdout.csv" if args.holdout else "second-block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool,path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for i,rows in enumerate(pool.imap(trial,old),1):
            writer.writerows(rows)
            f.flush()
            if i%10==0 or i==len(old):
                print(i,len(old),rows[-1],flush=True)
    path.with_suffix(".tmp").replace(path)
