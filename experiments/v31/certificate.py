"""Independent truth-table certificate for the exact LUT3 count (no synthesis imports)."""
from itertools import product
from pathlib import Path

def verify():
    universe=(1<<256)-1
    inputs=[0]+[sum(1<<r for r in range(256) if r&(1<<i)) for i in range(8)]
    def key(x):
        return min(x,x^universe)
    free={key(x) for x in inputs}
    requested=set()
    target={}
    for w in product((-1,0,1),repeat=8):
        t=sum(x*3**i for i,x in enumerate(w))
        if t<0:
            continue
        masks=[0]*4
        for b in range(256):
            c=sum((b>>i&1)==(s==1) for i,s in enumerate(w) if s)
            for k in range(4):
                masks[k]|=((c>>k)&1)<<b
        target[t]=masks
        requested.update(map(key,masks))
    requested-=free
    assert len(target)==3281
    path=Path(__file__).parent/"cache/net"
    values=inputs[:]
    def val(i):
        assert 0<=(i if i>=0 else ~i)<len(values)
        return values[i] if i>=0 else values[~i]^universe
    with path.open() as f:
        n,m=map(int,f.readline().split())
        for _ in range(n):
            op,*args=f.readline().split()
            x,y,z=map(val,map(int,args))
            if op=="step":
                v=x^(y&(universe^z))
            elif op=="xor":
                v=x^y
            else:
                raise ValueError(op)
            values.append(v)
        for t in range(m):
            assert [val(int(u)) for u in f.readline().split()]==target[t]
        assert not f.read().strip()
    assert m==len(target) and n==len(requested) and {key(v) for v in values[9:]}==requested
    print(m,"counters,",4*m,"output wires,",len(requested),"required functions,",n,"gates")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
