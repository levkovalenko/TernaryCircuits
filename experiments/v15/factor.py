"""Refactor the sparse product while keeping every input-to-output coefficient exact."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from inputs import HERE,c,path


@lru_cache(None)
def kernel():
    f=ct.CDLL(str(HERE/"extend.so")).extend_factor
    i32=np.ctypeslib.ndpointer("i4",flags="C_CONTIGUOUS")
    f.argtypes=[ct.c_int]*6+[i32]*6
    f.restype=ct.c_int
    return f


def load(key,sub):
    with np.load(path(key,sub)) as z:
        pairs=z["pairs"].astype("i4")
        sel=z["selector"].astype("i4")
        sizes=z["lengths"].tolist()
        perm=z["perm"] if sub else np.arange(128)
    widths=(8,)*16 if key[1]=="pair" else c.optimal_widths()[1]
    return pairs,sel,sizes,perm,widths


def metadata(pairs,sizes,perm,widths):
    assert sum(widths)==128 and max(widths)<=8 and sum(sizes)==len(pairs)
    size=129+len(pairs)
    seg=np.full(size,-1,"i4")
    code=np.zeros(size,"i4")
    cap=np.ones(size,"i4")
    cap[0]=0
    seg[1+perm]=np.repeat(np.arange(len(widths)),widths)
    code[1+perm]=np.concatenate([11**np.arange(k,dtype="i4") for k in widths])
    offset=129
    for level,n in enumerate(sizes):
        s=slice(offset,offset+n)
        a,b=pairs[offset-129:offset+n-129].T
        u,v=abs(a),abs(b)
        assert np.all((u>0)&(u<offset)&(v>0)&(v<offset))
        cap[s]=2*np.maximum(cap[u],cap[v])
        if level<3:
            assert np.all(seg[u]==seg[v])
            seg[s]=seg[u]
            code[s]=np.sign(a)*code[u]+np.sign(b)*code[v]
        offset+=n
    return seg,code,cap


def ops(pairs,sel):
    return int(len(pairs)+np.count_nonzero(sel)-len(sel))


def extend(state,height,arity):
    p,x,sizes,perm,widths=state
    seg,code,cap=metadata(p,sizes,perm,widths)
    assert np.all(cap[abs(x)].sum(axis=1)<=1<<height)
    sel=x.copy()
    # Each new row consumes two selector positions and returns one.
    pairs=np.empty((len(p)+np.count_nonzero(sel),2),dtype="i4")
    pairs[:len(p)]=p
    stat=np.zeros(4,"i4")
    added=kernel()(*sel.shape,len(widths),129+len(p),1<<height,arity,
                   sel,pairs,stat,seg,code,cap)
    if added<0:
        raise ValueError(f"extend_factor failed: {added}")
    result=pairs[:len(p)+added].copy(),sel,sizes+[added],perm,widths
    assert ops(p,x)-ops(*result[:2])==int(stat[0]+stat[1]+stat[3])
    return result,(*map(int,stat[:3]),added) if arity<4 else (*map(int,stat),added)


def validate(state,w,height):
    p,x,sizes,perm,widths=state
    _,_,cap=metadata(p,sizes,perm,widths)
    assert np.all(x.any(axis=1)) and abs(x).max()<len(cap)
    need=cap[abs(x)].sum(axis=1)
    assert need.max()<=1<<height
    values=np.zeros((len(cap),128),dtype="i2")
    values[1:129]=np.eye(128,dtype="i2")
    start=129
    for n in sizes:
        a,b=p[start-129:start+n-129].T
        values[start:start+n]=values[abs(a)]*np.sign(a).astype("i2")[:,None]+values[abs(b)]*np.sign(b).astype("i2")[:,None]
        start+=n
    out=np.zeros(w.shape,dtype="i2")
    for a in x.T:
        out+=values[abs(a)]*np.sign(a).astype("i2")[:,None]
    np.testing.assert_array_equal(out,w)
    return int(need.max()-1).bit_length(),int(np.count_nonzero(need>128))
