"""One-step errors using exact history, no future input or generated feedback."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v75.geometry import trace,weights,read,write

def predictor(x):
    G=x@x.T
    C=np.zeros((32,64))
    best=np.zeros_like(C)
    for t in range(32,64):
        indices=np.arange(t-16,t)
        A=G[t-16:t,t-16:t]
        b=G[t-16:t,t]
        # Minimum norm projection also handles repeated embedding vectors.
        C[t-32,indices]=np.linalg.lstsq(A,b,rcond=1.e-12)[0]
        j=np.argmax(b**2/A.diagonal())
        best[t-32,indices[j]]=b[j]/A[j,j]
    return best,C

def omitted(x,k):
    blocks=x.reshape(32,-1,128)
    count=blocks.shape[1]//k
    assert count*k==blocks.shape[1]
    ids=np.argsort(np.sum(blocks**2,axis=2),axis=1,kind='stable')[:,:count]
    out=np.zeros_like(blocks)
    ii=np.arange(32)[:,None]
    out[ii,ids]=blocks[ii,ids]
    return out.reshape(x.shape)

def collect():
    fn=ct.CDLL(str(root/'cache/dense.so')).expand
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
    fn.restype=ct.c_uint64
    model=np.memmap(root.parent/'v17/cache/model.gguf',mode='r',dtype='u1')
    pos={r[0]:int(r[3]) for r in (s.split() for s in (root/'cache/manifest').read_text().splitlines())}
    result=[]
    for i,(name,q,x) in enumerate(trace()):
        m=weights[name]
        rows,ng=int(m['rows']),int(m['groups'])
        best,C=predictor(x)
        target=x[32:]
        residual=target-C@x
        prev=target-x[31:63]
        single=target-best@x
        variants={'prev':prev,'best':single,'span':residual}
        for k in (8,4,2):
            variants[f'span{k}']=omitted(residual,k)
            variants[f'zero{k}']=omitted(target,k)
        # Stack all local errors as inputs. W(x-p)=Wx-Wp in real arithmetic.
        batch=np.vstack([target,*variants.values()]).astype(np.float32)
        squared=np.zeros(len(batch))
        nnz=0
        for offset in range(0,rows,2048):
            n=min(2048,rows-offset)
            W=np.empty((n,128*ng),dtype='f')
            nnz+=fn(model.ctypes.data+pos[name]+offset*28*ng,W.ctypes.data,n*ng)
            z=batch@W.T
            squared+=np.einsum('ij,ij->i',z,z,dtype='d')
            if not offset:
                # Independent check of the projection identity at the output.
                y=x@W[:16].astype('d').T
                np.testing.assert_allclose(z[96:128,:16],y[32:]-C@y,rtol=1.e-4,
                                          atol=1.e-5*max(1,np.abs(y).max()))
        assert nnz==int(m['nnz'])
        x2=np.sum(batch.astype('d').reshape(-1,32,ng*128)**2,axis=(1,2))
        y2=squared.reshape(-1,32).sum(1)
        assert np.isfinite(y2).all() and y2[0]>0
        record=dict(name=name)
        for tag,e in [('x',x2),('y',y2)]:
            for j,key in enumerate(variants,1):
                record[f'{tag}_{key}']=e[j]/e[0]
        result.append(record)
        if i%20==0: print('complete',i+1,name,flush=True)
    write(root/'out/errors.csv',result)

if __name__=='__main__': collect()
