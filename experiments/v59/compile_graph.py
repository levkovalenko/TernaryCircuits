"""Re-use the V54 synthesizer, cut infrequent nodes and emit flat programs."""
from pathlib import Path
import sys
import struct
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v53.sample import unpack
from v54 import hypergraph
from v25.report import read, write


class Capture(hypergraph.Circuit):
    def check(self,w,outputs):
        self.results = outputs
        super().check(w,outputs)
        return self


def lower(c,threshold,w):
    # References count the number of output rows reached, including indirect uses.
    uses = [0]*(len(c.nodes)+33)
    for x in c.results:
        uses[abs(x)] += 1
    for i in reversed(range(33,len(uses))):
        for x in c.nodes[i-33]:
            uses[abs(x)] += uses[i]
    wires = {i:i for i in range(1,33)}
    def expand(x):
        if not x:
            return []
        s = 1 if x>0 else -1
        if abs(x) in wires:
            return [s*wires[abs(x)]]
        a,b = c.nodes[abs(x)-33]
        return expand(a*s)+expand(b*s)

    shared = []
    basis = [np.zeros(32,dtype=int),*np.eye(32,dtype=int)]
    def val(x):
        return basis[x] if x>0 else -basis[-x]
    for i,(a,b) in enumerate(c.nodes,33):
        if uses[i]>=threshold:
            x,y = expand(a)+expand(b)
            wires[i] = len(basis)
            shared.extend([x,y])
            basis.append(val(x)+val(y))
    rows = [expand(x) for x in c.results]
    for r,row in zip(w,rows):
        assert np.array_equal(sum(map(val,row),basis[0]),r)
    n = len(shared)//2
    assert 32+n<512
    terms = [t for row in rows for t in row]
    code = [2*(abs(t)-1)+int(t<0) for t in shared+terms]
    program = struct.pack('<H64B',n,*map(len,rows))+struct.pack(f'<{len(code)}H',*code)
    adds = n+sum(max(0,len(row)-1) for row in rows)
    return program,n,len(terms),adds


def main():
    hypergraph.Circuit = Capture
    weights = np.fromfile('cache/weights',dtype='u1').reshape(321,64,28)
    manifest = read(Path('../v53/out/sample.csv'))
    ref = read(Path('../v54/out/costs.csv'))
    results = []
    files = {k:bytearray() for k in [2,4,8,65]}
    for i,block in enumerate(weights):
        u = unpack(block[:,:26])
        for h in range(4):
            w = u[:,h*32:h*32+32]
            circuit = hypergraph.solve(w,64)
            if h==int(manifest[i]['part32']):
                assert len(circuit.nodes)==int(ref[i]['64'])
            for k,blob in files.items():
                code,n,m,a = lower(circuit,k,w)
                if k==2:
                    assert a==len(circuit.nodes)
                if k==65:
                    assert a==np.maximum(0,np.count_nonzero(w,axis=1)-1).sum()
                blob.extend(code)
                results.append(dict(panel=i,part=h,threshold=k,shared=n,terms=m,adds=a,bytes=len(code)))
        if i%50==0:
            print(i,flush=True)
    for k,data in files.items():
        Path(f'cache/k{k}').write_bytes(data)
    write(Path('cache/programs.csv'),results)
    stats = []
    for k in files:
        subset = [r for r in results if r['threshold']==k]
        stats.append(dict(threshold=k,**{j:sum(r[j] for r in subset) for j in ('shared','terms','adds','bytes')},
                          max_wire=32+max(r['shared'] for r in subset)))
    write(Path('out/costs.csv'),stats)


if __name__=='__main__':
    main()
