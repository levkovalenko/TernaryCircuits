"""Extend each V53 panel to the full group of 128 and attach real Q8 inputs."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v53.sample import unpack
from v51.delta import inputs
from v25.report import read


def main(model):
    manifest = subprocess.check_output([sys.executable,'../v28/manifest.py',model],text=True)
    layout = {name:tuple(map(int,rest)) for name,*rest in map(str.split,manifest.splitlines())}
    records = read(Path('../v53/out/sample.csv'))
    trace = dict(inputs())
    blocks = np.empty((len(records),64,28),dtype='u1')
    acts = np.empty((len(records),64,4),dtype=next(iter(trace.values())).dtype)
    assert acts.dtype.itemsize==34 and len(records)==321
    with open(model,'rb') as file:
        for i,r in enumerate(records):
            names = list(filter(bool,[r['left'],r['right']]))
            g,h,start = (int(r[k]) for k in ('group128','part32','first_row'))
            for j,name in enumerate(names):
                _,ng,offset,_ = layout[name]
                for k in range(64//len(names)):
                    file.seek(offset+28*((start+k)*ng+g))
                    blocks[i,j+k*len(names)] = np.frombuffer(file.read(28),dtype='u1')
                q = trace[name][:,4*g:4*g+4]
                if not j:
                    acts[i] = q
                else:
                    assert acts[i].tobytes()==q.tobytes()
            w = unpack(blocks[i,:,:26])[:,32*h:32*(h+1)]
            assert hashlib.sha256(w.tobytes()).hexdigest()==r['sha256']
    blocks.tofile('cache/weights')
    acts.tofile('cache/inputs')
    for name in ['weights','inputs']:
        print(name,hashlib.sha256(Path('cache',name).read_bytes()).hexdigest())


if __name__=='__main__':
    main(sys.argv[1])
