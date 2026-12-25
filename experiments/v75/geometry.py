"""Chronological, per-matrix generalization of low-dimensional activation subspaces."""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v51.delta import inputs, weights
from v25.report import read, write

def trace():
    data=root.parent/'v48/cache/q8.bin'
    digest=sha256(data.read_bytes()).hexdigest()
    assert digest==(root/'out/trace.sha256').read_text().split()[0]
    for name,q in inputs():
        assert len(q)==64
        x=(q['q']*q['d'].astype('d')[:,:,None]).reshape(64,-1)
        assert np.isfinite(x).all()
        yield name,q,x

def collect():
    records=[]
    for name,_,x in trace():
        train,test=x[:32],x[32:]
        mean=train.mean(0)
        a,b=train-mean,test-mean
        lam,V=np.linalg.eigh(a@a.T)
        lam,V=lam[::-1],V[:,::-1]
        keep=lam>lam[0]*1.e-12
        assert 0<keep.sum()<=31
        captured=(V[:,keep].T@(a@b.T))**2/lam[keep,None]
        total=float(np.sum(b*b))
        seq=np.minimum(1,np.cumsum(lam)/lam.sum())
        rec=dict(name=name,rank=int(keep.sum()),rank90=np.searchsorted(seq,.9)+1,
                 participation=lam.sum()**2/(lam@lam),
                 mean_error=total/np.sum(test*test))
        for k in (1,4,8,16,24,31):
            rec[f'train{k}']=seq[k-1]
            rec[f'test{k}']=captured[:k].sum()/total
        basis=(V[:,keep].T@a)/np.sqrt(lam[keep,None])
        assert np.isclose(np.sum((b@basis.T)**2)/total,rec['test31'])
        records.append(rec)
    write(root/'out/geometry.csv',records)

def summary():
    rows=read(root/'out/geometry.csv')
    assert len(rows)==len(weights) and {r['name'] for r in rows}==weights.keys()
    for r in rows:
        for split in ('test','train'):
            v=[float(r[f'{split}{k}']) for k in (1,4,8,16,24,31)]
            assert 0<=min(v) and max(v)<=1+1e-10 and sorted(v)==v
        assert np.isclose(float(r['train31']),1)
    print('family matrices rank90 participation mean_RMSE train8 test8 train16 test16 test31')
    for fam in ['all',*sorted({name.split('.')[-2] for name in weights})]:
        group=[r for r in rows if fam=='all' or r['name'].split('.')[-2]==fam]
        mass=[int(weights[r['name']]['rows'])*int(weights[r['name']]['groups']) for r in group]
        def avg(key):
            return np.average([float(r[key]) for r in group],weights=mass)
        print(fam,len(group),*(f'{a:.6f}' for a in [avg('rank90'),avg('participation'),
              np.sqrt(avg('mean_error')),avg('train8'),avg('test8'),avg('train16'),avg('test16'),avg('test31')]))
    print('test31 >= 90%',sum(float(r['test31'])>=.9 for r in rows))
    print('test31 maximum',max((round(float(r['test31']),6),r['name']) for r in rows))

if __name__=='__main__':
    if '--collect' in sys.argv: collect()
    summary()
