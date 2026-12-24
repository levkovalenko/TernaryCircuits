"""Cross-projection common sums under the existing Q8 quantization."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v51.delta import inputs
from v25.report import read,write

def collect():
    costs=defaultdict(list)
    for r in read(root/'cache/groups.csv'):
        costs[int(r['layer']),r['pair']].append(r)
    assert len(costs)==80
    activations=dict(inputs())
    records=[]
    for (layer,kind),rows in costs.items():
        assert [int(r['group']) for r in rows]==list(range(160))
        prefix=f'blk.{layer}.'
        left,right=('attn_k','attn_v') if kind=='kv' else ('ffn_gate','ffn_up')
        a,b=[activations[prefix+tag+'.weight'] for tag in (left,right)]
        assert a.shape==b.shape
        shared=(a['q']==b['q']).all(axis=2)
        same=shared & (a['d']==b['d'])
        direct=np.array([int(r['direct']) for r in rows])
        saving=direct-np.array([int(r['shared']) for r in rows])
        assert (saving>=0).all()
        records.append(dict(layer=layer,pair=kind,steps=len(a),groups=a.size,
            identical=int(same.sum()),same_digits=int(shared.sum()),exact_vectors=int(same.all(1).sum()),
            digit_vectors=int(shared.all(1).sum()),direct=int(direct.sum()),
            ideal_saved=int(saving.sum()),actual_saved=int((shared*saving).sum())))
    write(root/'out/pairs.csv',records)

def validate():
    # Test the integer identity including -128, both sign cases and unequal scales.
    rng=np.random.default_rng(50)
    u,v=rng.integers(-1,2,(2,8192,32),dtype=np.int32)
    q=rng.integers(-128,128,u.shape,dtype=np.int32)
    q[:2]=np.array([[-128],[127]])
    s=np.sum(u*q*(u*v==1),axis=1)
    d=np.sum(u*q*(u*v==-1),axis=1)
    for w,other,delta in [(u,v,d),(v,u,-d)]:
        got=np.sum(w*q*(other==0),axis=1)+s+delta
        assert np.array_equal(got,np.sum(w*q,axis=1))

if __name__=='__main__':
    validate()
    if '--collect' in sys.argv: collect()
    data=read(root/'out/pairs.csv')
    for k,n in [('ffn',64),('kv',16),('all',80)]:
        part=[r for r in data if k=='all' or r['pair']==k]
        assert len(part)==n and len({(r['layer'],r['pair']) for r in part})==n
        def total(field):return sum(int(r[field]) for r in part)
        steps=int(data[0]['steps'])
        assert total('groups')==n*steps*160
        print(k,'exact groups/digits/all',total('identical'),total('same_digits'),total('groups'),
            'identical/digit/full vectors',total('exact_vectors'),total('digit_vectors'),steps*n)
        print('direct per step',total('direct'),'ideal saved',total('ideal_saved'),
              'realizable per step',round(total('actual_saved')/steps,1),
              'ideal %',round(100*total('ideal_saved')/total('direct'),4),
              'realizable %',round(100*total('actual_saved')/(steps*total('direct')),6))
