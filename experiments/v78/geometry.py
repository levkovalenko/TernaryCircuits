"""Look for near-null directions on the training span and test on later steps."""
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v75.geometry import weights,trace,read,write

def collect():
    records=[]
    for i,(name,q,x) in enumerate(trace()):
        with np.load(root.parent/'v77/cache'/f'{i}.npz') as cache:
            assert str(cache['name'])==name
            G=cache['gram']
            scale=cache['energy'].sum()/x.shape[1]
        A=x[:32]-x[:32].mean(0)
        lam,U=np.linalg.eigh(A@A.T)
        keep=lam>lam.max()*1e-12
        T=U[:,keep].T/np.sqrt(lam[keep,None])
        T-=T.mean(1,keepdims=True)
        B=T@x[:32]
        np.testing.assert_allclose(B@B.T,np.eye(len(B)),atol=1e-8)
        gain,V=np.linalg.eigh(T@G[:32,:32]@T.T)
        assert np.min(gain)>-1e-7*scale
        # Drop eight directions of smallest output gain. No test tuning.
        C=V[:,:8].T@T
        basis=C@x[:32]
        hold=x[32:]-x[:32].mean(0)
        proj=hold@basis.T
        coeff=proj@C
        removed=np.sum(proj**2)
        loss=np.trace(coeff@G[:32,:32]@coeff.T)
        assert np.isclose(loss,np.sum(proj**2*gain[:8]),rtol=1e-6)
        norm=np.trace(G[32:,32:])
        records.append(dict(name=name,rank=len(B),low=gain[0]/scale,high=gain[-1]/scale,
                   weak=np.count_nonzero(gain<.01*scale),null_lb=max(0,x.shape[1]-int(weights[name]['rows'])),
                   x_fraction=removed/np.sum(hold**2),y_error2=loss/norm))
    write(root/'out/spectrum.csv',records)

def summary():
    rows=read(root/'out/spectrum.csv')
    assert len(rows)==len(weights) and {r['name'] for r in rows}==weights.keys()
    print('family matrices min_gain median_min_gain weak_directions all_directions removed_input_fraction relative_output_error')
    for fam in ['all',*sorted({name.split('.')[-2] for name in weights})]:
        part=[r for r in rows if fam=='all' or r['name'].split('.')[-2]==fam]
        mass=[int(weights[r['name']]['rows'])*int(weights[r['name']]['groups']) for r in part]
        low=[float(r['low']) for r in part]
        x,y=[np.average([float(r[k]) for r in part],weights=mass) for k in ('x_fraction','y_error2')]
        print(fam,len(part),f'{min(low):.6f} {np.median(low):.6f}',*(sum(int(r[k]) for r in part) for k in ('weak','rank')),f'{x:.6f} {np.sqrt(y):.6f}')
    print('guaranteed nontrivial full-domain null space',sum(int(r['null_lb'])>0 for r in rows))
    print('max input energy removed',max((round(float(r['x_fraction']),6),r['name']) for r in rows))
if __name__=='__main__':
    if '--collect' in sys.argv: collect()
    summary()
