"""One more factor at two depth budgets. Validation is on the complete basis."""
import argparse
from contextlib import chdir
import csv
import multiprocessing as mp
import numpy as np
from inputs import CACHE,OUT,OLD,c,refs,matrix
from factor import load,extend,validate,ops

FIELDS="block kind group height baseline two three reuse added raw depth over7".split()


def savepath(key,h):
    b,k,g=key
    return CACHE/f"factor-{b}-{k}-{g:03d}-{h}.npz"


def trial(key):
    sub=key in changed
    start=load(key,sub)
    w=matrix(raw,key)
    base=int(changed[key]["ops"]) if sub else old[key]
    assert ops(*start[:2])==base
    assert validate(start,w,7)==(7,0)
    rows=[]
    for h in (7,8):
        result,stat=extend(start,h,3)
        depth,count=validate(result,w,h)
        p,x,sizes,perm,widths=result
        rows.append((*key,h,base,*stat,ops(p,x),depth,count))
        np.savez(savepath(key,h),pairs=p,selector=x,lengths=sizes,perm=perm,widths=widths)
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    CACHE.mkdir(exist_ok=True)
    with chdir(OLD):
        raw=c.base.load_all() if args.holdout else {0:c.base.tensors()}
    old,changed=refs(args.holdout)
    path=OUT/("holdout.csv" if args.holdout else "block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool,path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(FIELDS)
        for i,rows in enumerate(pool.imap(trial,old),1):
            writer.writerows(rows)
            f.flush()
            if i%10==0 or i==len(old):
                print(i,len(old),rows[-1],flush=True)
    path.with_suffix(".tmp").replace(path)
