"""Independent integer replay of the example trees and the streaming traversal."""
from contextlib import chdir
import numpy as np
from experiment import OUT,OLD,tensors,group,decode
from catalog import build


def verify(w,log,star=False):
    selectors=[w.astype("i2")]
    bases=[np.eye(128,dtype="i2")]
    depths=[0]
    best=np.count_nonzero(w,axis=1)
    assigned=np.zeros(len(w),dtype="i4")
    for step,(parent,t,gain,d) in enumerate(log,1):
        assert 0<=parent<step and (not star or parent==0)
        assert d==depths[parent]+1
        depths.append(int(d))
        i=2*(t//2)
        sign=1 if t%2==0 else -1
        b=bases[parent].copy()
        b[i]+=sign*b[i+1]
        a=selectors[parent].copy()
        a[:,i+1]-=sign*a[:,i]
        bases.append(b)
        selectors.append(a)
        length=np.count_nonzero(a,axis=1)
        use=(abs(a).max(axis=1)<=1)&(length<best)
        assert int((best[use]-length[use]).sum())==gain
        best[use]=length[use]
        assigned[use]=step
    for j in np.unique(assigned):
        ids=np.flatnonzero(assigned==j)
        a=selectors[j][ids]
        assert abs(a).max()<=1
        np.testing.assert_array_equal(a@bases[j],w[ids])
    return int(best.sum()-len(w)+len(log))


def stream(w,x,widths,hybrid=None):
    # Interleave construction and scatter. Only inputs, one stack and row
    # accumulators are charged here. Python/NumPy scratch and routing are separate.
    result=np.zeros((len(w),x.shape[1]),dtype="i4")
    seen=np.zeros(len(w),dtype=bool)
    slots=max(widths)-1 if hybrid is None else max(len(hybrid[k][2])+1 for k in widths)
    stack=np.empty((slots,x.shape[1]),dtype="i4")
    offset=built=added=peak=0
    for k in widths:
        forms,parent,_,_=build(k)
        children=[[] for _ in forms]
        for j,(p,unit) in enumerate(parent):
            if p:
                children[p].append((j,unit))
        codes=w[:,offset:offset+k]@(3**np.arange(k,dtype="i4"))
        order=np.argsort(abs(codes),kind="stable")
        ends=np.cumsum(np.bincount(abs(codes),minlength=len(forms)))
        def consume(node,value):
            nonlocal added
            ids=order[ends[node-1]:ends[node]]
            if len(ids):
                block=value*np.sign(codes[ids])[:,None]
                used=seen[ids]
                result[ids[~used]]=block[~used]
                result[ids[used]]+=block[used]
                added+=int(used.sum())
                seen[ids]=True
        def visit(node,value,depth):
            nonlocal built,peak
            consume(node,value)
            for child,unit in children[node]:
                pos=int(np.flatnonzero(forms[abs(unit)])[0])
                stack[depth]=value+int(np.sign(unit))*x[offset+pos]
                built+=1
                peak=max(peak,depth+1)
                visit(child,stack[depth],depth+1)
        if hybrid is None:
            for i in range(k):
                visit(3**i,x[offset+i],0)
        else:
            sequence,links,core=hybrid[k]
            saved={int(node):stack[i] for i,node in enumerate(core)}
            peak=max(peak,len(core)+1)
            for i in range(k):
                saved[3**i]=x[offset+i]
                consume(3**i,x[offset+i])
            for target in sequence:
                a,b=map(int,links[target])
                dst=saved.get(int(target),stack[-1])
                dst[:]=int(np.sign(a))*saved[abs(a)]+int(np.sign(b))*saved[abs(b)]
                consume(target,dst)
                built+=1
        offset+=k
    assert offset==128 and np.all(seen)
    return result,built,added,peak


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with chdir(OLD):
        raw=tensors()
    x=np.column_stack((np.eye(128,dtype="i4"),
                       np.random.default_rng(42).integers(-128,128,(128,32),dtype="i4")))
    for name,w,widths in (("pair",group(raw,0),[8]*16),
                         ("down",decode(raw["down"][:,0,:]),[6]*5+[7]*14)):
        with np.load(OUT/f"{name}.npz") as f:
            for mode in ("star","tree"):
                ops=verify(w,f[mode],mode=="star")
                print(name,mode,"edges",len(f[mode]),"ops",ops,"exact")
        out,built,added,peak=stream(w,x,widths)
        np.testing.assert_array_equal(out,w@x)
        print(name,"stream rows",len(w),"basis=128 int8=32 built",built,
              "reduction",added,"ops",built+added,"stack",peak,"exact")
        with np.load(OUT/"hybrid.npz") as plans:
            hybrid={k:tuple(plans[f"{key}{k}"] for key in ("order","pairs","core"))
                    for k in set(widths)}
        other,b,c,slots=stream(w,x,widths,hybrid)
        np.testing.assert_array_equal(out,other)
        assert (b,c)==(built,added)
        print(name,"hybrid ops",b+c,"slots",slots,"exact")
