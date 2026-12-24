"""A small reusable core with streamed terminal forms and optimal arrival depth."""
import numpy as np
from experiment import OUT
from catalog import build


def schedule(k):
    if k not in (6,7,8):
        raise ValueError(k)
    forms,_,_,demand=build(k)
    mid=(k+1)//2
    # Every singleton in one half has a partner among ANY three of the other half.
    bridges={(mid+j,j) for j in range(k-mid)}
    if mid==4:
        bridges.update((mid+j,(j+1)%4) for j in range(k-mid))
    code=3**np.arange(k,dtype="i4")
    pairs=np.zeros((len(forms),2),dtype="i4")
    deg=np.count_nonzero(forms,axis=1)
    for idx in np.flatnonzero(deg>=2):
        f=forms[idx]
        left=[int(i) for i in np.flatnonzero(f) if i<mid]
        right=[int(i) for i in np.flatnonzero(f) if i>=mid]
        if not left or not right:
            support=left+right
            cut=support[:len(support)//2]
        elif len(left)+len(right)==4 and min(len(left),len(right))==1:
            cut=next([i,j] for i in right for j in left if (i,j) in bridges)
        else:
            cut=left
        a=int(f[cut]@code[cut])
        pairs[idx]=a,idx-a
    order=np.flatnonzero(deg>=2)
    order=order[np.argsort(deg[order],kind="stable")]
    # Use permanent slots only for non-input forms referenced by other additions.
    parents=np.unique(abs(pairs))
    core=parents[deg[parents]>=2]
    assert len(core)<=sum((3**n-1)//2-n for n in (mid,k-mid))+2*len(bridges)
    np.testing.assert_array_equal(
        (forms[abs(pairs[order])]*np.sign(pairs[order])[...,None]).sum(axis=1),forms[order])
    assert np.all(deg[abs(pairs[order])]<deg[order,None])
    np.testing.assert_array_equal(demand[order,1],2*demand[abs(pairs[order]),1].max(axis=1))
    return order,pairs,core


def evaluate(k,plans):
    # Execute every form on all basis inputs. One scratch slot for terminal nodes.
    order,pairs,core=plans
    forms=build(k)[0]
    values=np.zeros((k+len(core)+1,k),dtype="i4")
    values[:k]=np.eye(k,dtype="i4")
    index=np.full(len(forms),-1,dtype="i4")
    index[3**np.arange(k)]=np.arange(k)
    index[core]=k+np.arange(len(core))
    done=np.count_nonzero(forms,axis=1)==1
    for target in order:
        args=pairs[target]
        src=index[abs(args)]
        assert np.all(src>=0) and done[abs(args)].all()
        dest=index[target]  # -1 is the last slot, consumed before the next addition.
        values[dest]=(values[src]*np.sign(args)[:,None]).sum(axis=0)
        if not np.array_equal(values[dest],forms[target]):
            raise AssertionError(target)
        done[target]=True
    assert done[1:].all()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    archive={}
    for k in (6,7,8):
        plans=schedule(k)
        evaluate(k,plans)
        for key,v in zip(("order","pairs","core"),plans):
            archive[f"{key}{k}"]=v
        order,pairs,core=plans
        ordinary=build(k)[2]
        baseline=len(np.intersect1d(abs(ordinary),order))
        print(f"k={k} adds={len(order)} sorted_split_core={baseline} "
              f"hybrid_core={len(core)} scratch=1 depth=3 exact")
    np.savez_compressed(OUT/"hybrid.npz",**archive)
