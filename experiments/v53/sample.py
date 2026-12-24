"""One reproducible real panel for each projection or V50 input pair."""
import csv
from hashlib import sha256
import mmap
from pathlib import Path
import random
import subprocess
import sys
import numpy as np


def unpack(src):
    u = np.empty((len(src),128),dtype=np.int8)
    for start,offset,width,depth in [(0,0,16,5),(80,16,8,5),(120,24,2,4)]:
        data = src[:,offset:offset+width].astype(np.int32)
        for j in range(depth):
            u[:,start+j*width:start+(j+1)*width] = ((data*3**j % 256)*3 >> 8)-1
    return u


def generate(model):
    manifest = subprocess.check_output([sys.executable,'../v28/manifest.py',model],text=True)
    layout = {name:tuple(map(int,rest)) for name,*rest in map(str.split,manifest.splitlines())}
    rng = random.Random(53)
    pairs = {}
    with open('../v50/out/pairs.csv') as f:
        for record in csv.DictReader(f):
            assert record['steps']==record['exact_vectors']=='64'
            a,b = ('ffn_gate','ffn_up') if record['pair']=='ffn' else ('attn_k','attn_v')
            prefix = 'blk.'+record['layer']+'.'
            pairs[prefix+a+'.weight'] = prefix+b+'.weight'
    panels = []
    with open(model,'rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm, open('cache/sample.csv','w') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['id','left','right','first_row','group128','part32','sha256'])
        for name,(rows,groups,_,_) in layout.items():
            if name in pairs.values():
                continue
            names = [name,pairs[name]] if name in pairs else [name]
            n = 64//len(names)
            r,g,h = rng.randrange(rows//n)*n,rng.randrange(groups),rng.randrange(4)
            panel = np.empty((64,32),dtype=np.int8)
            for i,key in enumerate(names):
                assert layout[key][:2]==(rows,groups)
                offset = layout[key][2]+(r*groups+g)*28
                src = np.ndarray((n,26),dtype=np.uint8,buffer=mm,offset=offset,strides=(groups*28,1))
                panel[i::len(names)] = unpack(src)[:,32*h:32*(h+1)]
                del src
            writer.writerow([len(panels),name,pairs.get(name,''),r,g,h,sha256(panel.tobytes()).hexdigest()])
            panels.append(panel)
    assert len(panels)==321 and len(pairs)==80
    np.save('cache/panels.npy',panels)
    path = Path('out/sample.csv')
    data = Path('cache/sample.csv').read_bytes()
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)


if __name__=='__main__':
    generate(sys.argv[1])
