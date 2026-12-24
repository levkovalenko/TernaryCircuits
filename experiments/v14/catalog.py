"""Full segmented dictionaries, generated either by shears or by balanced sums."""
from contextlib import chdir
import argparse
import csv
from functools import lru_cache
import multiprocessing as mp
import numpy as np
from experiment import OUT,OLD,tensors,load_all,group,decode


@lru_cache(None)
def build(k):
    # Positive balanced ternary number, using 1-based slot IDs. Units are free.
    count=(3**k-1)//2
    forms=np.zeros((count+1,k),dtype="i4")
    parent=np.zeros((count+1,2),dtype="i4")
    split=np.zeros_like(parent)
    heights=np.zeros((count+1,2),dtype="i4")
    powers=3**np.arange(k,dtype="i4")
    for idx in range(1,count+1):
        a=idx
        for j in range(k):
            digit=(a+1)%3-1
            forms[idx,j]=digit
            a=(a-digit)//3
        support=np.flatnonzero(forms[idx])
        terms=powers[support]*forms[idx,support]
        if len(terms)==1:
            continue
        # The largest nonzero index stays the pivot on the entire path.
        parent[idx]=idx-terms[0],terms[0]
        half=len(terms)//2
        split[idx]=terms[half:].sum(),terms[:half].sum()
    # Numeric order need not be topological. Support size is.
    degree=np.count_nonzero(forms,axis=1)
    for h in range(2,k+1):
        rows=np.flatnonzero(degree==h)
        for t,plan in enumerate((parent,split)):
            refs=plan[rows]
            assert np.all(degree[abs(refs)]<h)
            got=(forms[abs(refs)]*np.sign(refs)[...,None]).sum(axis=1)
            np.testing.assert_array_equal(got,forms[rows])
            heights[rows,t]=1+heights[abs(refs),t].max(axis=1)
    assert np.count_nonzero(parent[:,0])==np.count_nonzero(split[:,0])==count-k
    assert np.all(heights[1:,0]==degree[1:]-1)
    assert np.all(heights[1:,1]==np.ceil(np.log2(degree[1:])))
    np.testing.assert_array_equal(forms@powers,np.arange(count+1))
    demand=1<<heights
    demand[0]=0
    return forms,parent,split,demand


def profile(w,kind):
    widths=[8]*16 if kind=="pair" else [6]*5+[7]*14
    loads=np.zeros((len(w),2),dtype="i4")
    offset=built=terms=0
    for k in sorted(set(widths)):
        n=widths.count(k)
        forms,_,_,demand=build(k)
        built+=n*(len(forms)-1-k)
        x=w[:,offset:offset+n*k].reshape(len(w),n,k)
        offset+=n*k
        ids=x@(3**np.arange(k,dtype="i4"))
        np.testing.assert_array_equal(forms[abs(ids)]*np.sign(ids)[...,None],x)
        terms+=np.count_nonzero(ids)
        loads+=demand[abs(ids)].sum(axis=1,dtype="i4")
    assert offset==128 and np.all(loads>0)
    # Minimum attainable binary reduction depth given fixed arrival depths.
    depths=np.searchsorted(1<<np.arange(16),loads)
    assert np.all(depths[:,0]>=depths[:,1]) and depths.max()<=11
    return built,terms,built+terms-len(w),depths


def trial(item):
    b,k,g=item
    w=group(raw[b],g) if k=="pair" else decode(raw[b]["down"][:,g,:])
    built,terms,ops,depths=profile(w,k)
    return (*item,len(w),built,terms,ops,*[int((depths[:,t]>7).sum()) for t in (0,1)],
            *depths.max(axis=0))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--holdout",action="store_true")
    args=cli.parse_args()
    with chdir(OLD):
        raw=load_all() if args.holdout else {0:tensors()}
    data={}
    for k in (6,7,8):
        _,a,b,_=build(k)
        data[f"chain{k}"]=a
        data[f"balanced{k}"]=b
    if not args.holdout:
        np.savez_compressed(OUT/"catalog.npz",**data)
    items=[(b,k,g) for b in sorted(raw) for k,n in (("pair",40),("down",136))
           for g in range(n)]
    path=OUT/("depth-holdout.csv" if args.holdout else "depth-block0.csv")
    with mp.get_context("fork").Pool(args.jobs) as pool,path.with_suffix(".tmp").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("block kind group rows built terms ops chain_over7 balanced_over7 chain_max balanced_max".split())
        writer.writerows(pool.imap(trial,items))
    path.with_suffix(".tmp").replace(path)
