"""Use only the old V48 trace. Choose one FFN energy budget before fresh runs."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v75.geometry import trace,weights,read,write

def collect():
    records=[]
    for i,(name,q,x) in enumerate(trace()):
        if '.ffn_' not in name: continue
        with np.load(root.parent/'v77/cache'/f'{i}.npz') as c:
            assert str(c['name'])==name
            e=c['energy']
        a=np.sum(x.reshape(64,-1,128)**2,axis=2)*e
        a=np.sort(a,axis=1)
        total=a.sum(1)
        cum=a.cumsum(1)
        for permille in [2,5,10,12,14,16,18,20,40]:
            count=np.minimum((cum<=total[:,None]*permille/1000).sum(1),len(e)//8)
            loss=(a*(np.arange(len(e))<count[:,None])).sum(1)/total
            for start in [0,32]:
                s=slice(start,start+32)
                records.append(dict(name=name,permille=permille,start=start,
                    omitted=int(count[s].sum()),mean_proxy=float(loss[s].mean())))
    write(root/'out/calibration.csv',records)

def summary():
    rows=read(root/'out/calibration.csv')
    n=lambda name:int(weights[name]['rows'])
    mass=lambda name:n(name)*int(weights[name]['groups'])
    assert len(rows)==192*2*9
    def results(p,start):
        part=[r for r in rows if int(r['permille'])==p and int(r['start'])==start]
        assert len({r['name'] for r in part})==len(part)==192
        fraction=sum(int(r['omitted'])*n(r['name']) for r in part)/(32*sum(map(mass,weights)))
        proxy=sum(float(r['mean_proxy'])*mass(r['name']) for r in part)/sum(mass(r['name']) for r in part)
        return fraction,proxy
    # Mean energy proxy in FFN <= 1%. Larger skip fraction wins, ties prefer smaller cap.
    choices=[2,5,10,12,14,16,18,20,40]
    best=max((p for p in choices if results(p,0)[1]<=0.01),key=lambda p:results(p,0)[0])
    print('cap_per_mille train_network_skipped train_ffn_proxy')
    for p in choices: print(p,*(f'{x:.7f}' for x in results(p,0)))
    print('held_out',best,*(f'{x:.7f}' for x in results(best,32)))
    print('chosen',best)

if __name__=='__main__':
    if '--collect' in sys.argv: collect()
    summary()
