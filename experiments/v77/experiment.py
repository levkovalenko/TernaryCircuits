"""One pass over the real weights. Retain the output Gram matrix and row sketches."""
from pathlib import Path
import sys
import ctypes as ct
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v75.geometry import trace,weights,read,write

def project(G):
    C=np.zeros((32,64))
    for j in range(32,64):
        h=slice(j-16,j)
        C[j-32,h]=np.linalg.lstsq(G[h,h],G[h,j],rcond=1e-12)[0]
    return C

def err(G,C):
    D=np.eye(64)[32:]-C
    return np.trace(D@G@D.T)/np.trace(G[32:,32:])

def collect():
    fn=ct.CDLL(str(root/'cache/dense.so')).expand
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
    fn.restype=ct.c_uint64
    model=np.memmap(root.parent/'v17/cache/model.gguf',mode='r',dtype='u1')
    pos={r[0]:int(r[3]) for r in (s.split() for s in (root/'cache/manifest').read_text().splitlines())}
    result=[]
    rng=np.random.default_rng(77)
    for i,(name,q,x) in enumerate(trace()):
        m=weights[name]
        rows,ng=int(m['rows']),int(m['groups'])
        ids=rng.choice(rows,256,replace=False)
        sketch=np.empty((256,128*ng),dtype='f')
        nnz=0
        G=np.zeros((64,64))
        energy=np.zeros(ng)
        xf=x.astype('f')
        for offset in range(0,rows,2048):
            n=min(2048,rows-offset)
            W=np.empty((n,128*ng),dtype='f')
            nnz+=fn(model.ctypes.data+pos[name]+offset*28*ng,W.ctypes.data,n*ng)
            z=(xf@W.T).astype('d')
            G+=z@z.T
            w=W.reshape(n,ng,128)
            energy+=np.einsum('ijk,ijk->j',w,w,dtype='d')
            take=(ids>=offset)&(ids<offset+n)
            sketch[take]=W[ids[take]-offset]
        assert nnz==int(m['nnz'])
        z=x@sketch.astype('d').T
        X=x@x.T
        record=dict(name=name)
        for tag,M in [('input',X),('oracle',G),('rows32',z[:,:32]@z[:,:32].T),
                      ('rows128',z[:,:128]@z[:,:128].T),('rows256',z@z.T),
                      ('block', (x*np.repeat(energy/energy.mean(),128))@x.T)]:
            C=project(M)
            record[tag]=err(G,C)
        assert record['oracle']<=min(record[k] for k in ('input','rows32','rows128','rows256','block'))+1e-9
        result.append(record)
        np.savez(root/'cache'/f'{i}.npz',name=name,ids=ids,gram=G,energy=energy,sketch=sketch[:32])
        if i%20==0: print('complete',i+1,name,flush=True)
    write(root/'out/metrics.csv',result)

if __name__=='__main__': collect()
