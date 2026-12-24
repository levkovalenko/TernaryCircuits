"""Compile a signed circuit into actual rectangular sparse factors.

Indices are signed, one-based column numbers, padded by zeros. A copy costs
no arithmetic but occupies one matrix entry and counts towards the width.
"""
import hashlib
import numpy as np


def refmap(x,mapping):
    return mapping[abs(x)]*np.sign(x)


def compile_product(state):
    from factor import metadata
    pairs,sel,sizes,perm,widths=state
    _,_,caps=metadata(pairs,sizes,perm,widths)
    # Canonicalize signed operand pairs in order of arithmetic depth.
    ids=np.arange(len(caps),dtype="i4")
    start=129
    layers=[]
    for level in range(1,int(caps.max()).bit_length()):
        old=np.flatnonzero(caps==1<<level)
        a,b=refmap(pairs[old-129],ids).T
        flip=abs(a)>abs(b)
        a,b=np.where(flip,b,a),np.where(flip,a,b)
        assert np.all(abs(a)<=abs(b))
        code=abs(a).astype("i8")*(2*start+1)+np.sign(a)*b
        _,first,inv=np.unique(code,return_index=True,return_inverse=True)
        layer=np.column_stack((abs(a[first]),np.sign(a[first])*b[first]))
        ids[old]=np.sign(a)*(start+inv)
        layers.append((start,layer))
        start+=len(layer)
    target=refmap(sel,ids)
    merged=len(caps)-start
    # Compile backwards. Values with no consumer need no output row.
    needed=np.unique(abs(target[target!=0]))
    plan=[]
    for offset,layer in reversed(layers):
        pivot=int(np.searchsorted(needed,offset))
        carry=needed[:pivot]
        nodes=layer[needed[pivot:]-offset]
        plan.append((needed,carry,nodes))
        needed=np.union1d(carry,abs(nodes).ravel())
    assert np.all((needed>=1)&(needed<=128))
    # Materialize the product, including identity rows across skipped levels.
    factors=[]
    for needed,carry,nodes in reversed(plan):
        mat=np.zeros((len(carry)+len(nodes),2),dtype="i4")
        mat[:len(carry),0]=refmap(carry,ids)
        mat[len(carry):]=refmap(nodes,ids)
        factors.append(mat)
        ids[needed]=np.arange(1,len(needed)+1)
    target=refmap(target,ids)
    factors.append(target)
    separate_columns(factors)
    dead=start-129-sum(len(nodes) for _,_,nodes in plan)
    return factors,merged,dead


def separate_columns(factors):
    # Repeated operands (e.g. x+x in a paid residual) must use distinct
    # columns in a ternary matrix. Insert a pure routing factor
    # to avoid recomputing or implicitly charging a scalar multiplication.
    for i in reversed(range(len(factors))):
        mat=factors[i]
        if mat.shape[1]==2:
            rows=np.flatnonzero((mat[:,0]!=0)&(abs(mat[:,0])==abs(mat[:,1])))
        else:
            ids=np.sort(abs(mat),axis=1)
            rows=np.flatnonzero(np.any((ids[:,1:]==ids[:,:-1])&(ids[:,1:]!=0),axis=1))
        if not len(rows):
            continue
        n=len(factors[i-1]) if i else 128
        copies={}
        for r in rows:
            seen={}
            for j,ref in enumerate(mat[r]):
                if ref==0:
                    continue
                idx=abs(int(ref))
                count=seen.get(idx,0)
                if count:
                    mat[r,j]=np.sign(ref)*copies.setdefault((idx,count),n+len(copies)+1)
                seen[idx]=count+1
        duplicate=np.array([j for j,_ in copies],dtype="i4")
        route=np.r_[np.arange(1,n+1,dtype="i4"),duplicate]
        factors.insert(i,route[:,None])


def audit(factors,x):
    if x.dtype!=np.int32 or x.ndim!=2 or len(x)!=128 or int(x.max())>32767 or int(x.min())< -32768:
        raise ValueError("Expected 128 x batch int32 inputs within signed 16-bit range")
    if sum(a.shape[1]>1 for a in factors)>9:
        raise ValueError("Invalid factor count")
    demand=np.ones(128,dtype="i8")
    adds=0
    for i,mat in enumerate(factors):
        if mat.ndim!=2 or mat.dtype!=np.int32 or not len(mat) or not mat.any(axis=1).all():
            raise ValueError("Empty or invalid row")
        if mat.shape[1]>(32 if i==len(factors)-1 else 2) or mat.min() < -len(x) or mat.max()>len(x):
            raise ValueError("Invalid reference")
        ids=abs(mat)
        sorted_ids=np.sort(ids,axis=1)
        if np.any((sorted_ids[:,1:]==sorted_ids[:,:-1])&(sorted_ids[:,1:]!=0)):
            raise ValueError("Repeated column in a ternary factor")
        demand=np.r_[0,demand][ids].sum(axis=1)
        if i+1<len(factors):
            # A binary row arrives one level after its slower operand.
            demand=np.left_shift(1,np.searchsorted(1<<np.arange(16),demand))
        y=np.zeros((len(mat),x.shape[1]),dtype="i4")
        # No cost is charged for signs, first assignment, or zero padding.
        for col in mat.T:
            nz=np.flatnonzero(col)
            y[nz]+=np.sign(col[nz])[:,None]*x[abs(col[nz])-1]
        x=y
        adds+=np.count_nonzero(mat)-len(mat)
    return x,int(adds),int(demand.max()-1).bit_length(),int(np.count_nonzero(demand>128))


def digest(factors):
    h=hashlib.sha256()
    for a in factors:
        h.update(np.asarray(a.shape,dtype="<i4").tobytes())
        h.update(a.astype("<i4").tobytes())
    return h.hexdigest()


def read_product(path):
    with np.load(path,allow_pickle=False) as data:
        return [data[f"f{i}"] for i in range(len(data.files))]
