"""Multi-output Boolean synthesis on eight inputs. Lit ~i denotes NOT i."""
from functools import lru_cache

ALL=(1<<256)-1
INPUTS=[sum(1<<b for b in range(256) if b>>i&1) for i in range(8)]


def idx(i):
    return i if i>=0 else ~i


def weights(t):
    assert 0<=t<=3280
    return tuple((t+3280)//(3**i)%3-1 for i in range(8))


@lru_cache(None)
def truth(t):
    w=weights(t)
    m=sum((v!=0)<<j for j,v in enumerate(w))
    n=sum((v<0)<<j for j,v in enumerate(w))
    # For one bit plane, count true literals. Subtract popcount(n) for
    # a single plane, or add it once after signed int8 reconstruction.
    out=[0]*4
    for b in range(256):
        count=((b&m)^n).bit_count()
        assert count-n.bit_count()==sum(v*(b>>j&1) for j,v in enumerate(w))
        for k in range(4):
            out[k]|=(count>>k&1)<<b
    return tuple(out)


class Net:
    def __init__(self):
        self.values=[0]+INPUTS
        self.ids={v:i for i,v in enumerate(self.values)}
        self.gates={}
        self.roots=[]

    def val(self,i):
        return self.values[idx(i)] ^ (ALL if i<0 else 0)

    def known(self,v):
        if v in self.ids:
            return self.ids[v]
        if v^ALL in self.ids:
            return ~self.ids[v^ALL]
        return None

    def gate(self,op,a,b,c=0):
        x,y,z=map(self.val,(a,b,c))
        if op=="and": v=x&y
        elif op=="xor": v=x^y
        elif op=="mux": v=(x&y)|((ALL^x)&z)
        elif op=="maj": v=(x&y)|(z&(x^y))
        elif op=="par": v=x^y^z
        else: raise ValueError(op)
        node=self.known(v)
        if node is None:
            node=len(self.values)
            self.values.append(v)
            self.ids[v]=node
            self.gates[node]=(op,a,b,c)
        return node

    def add(self,t,roots):
        assert tuple(map(self.val,roots))==truth(t)
        self.roots.append(roots)

    def cone(self,roots):
        todo=list(map(idx,roots))
        active=set()
        while todo:
            u=todo.pop()
            if u>8 and u not in active:
                active.add(u)
                todo.extend(map(idx,self.gates[u][1:]))
        return active

    def live(self):
        return sorted(self.cone(i for outputs in self.roots for i in outputs))

    def stats(self):
        depth=[0]*len(self.values)
        live=self.live()
        for u in live:
            depth[u]=1+max(depth[idx(i)] for i in self.gates[u][1:])
        distinct={idx(i) for o in self.roots for i in o if idx(i)>8}
        separate=sum(len(self.cone(o)) for o in self.roots)
        return dict(gates=len(live),depth=max(depth),distinct_outputs=len(distinct),
                    internal=len(live)-len(distinct),sum_cones=separate,
                    shared_pct=round(100*(1-len(live)/separate),3))

    def write(self,path):
        # Compact topological numbering. Input complemented edges are free
        # in a truth table opcode, not necessarily on an arbitrary CPU.
        live=self.live()
        remap={u:i for i,u in enumerate([*range(9),*live])}
        def lit(u):
            return remap[u] if u>=0 else ~remap[~u]
        with open(path,"w") as f:
            print(len(live),len(self.roots),file=f)
            for u in live:
                op,*args=self.gates[u]
                print(op,*map(lit,args),file=f)
            for row in self.roots:
                print(*map(lit,row),file=f)


def bdd():
    net=Net()
    def visit(v):
        hit=net.known(v)
        if hit is not None:
            return hit
        for j,x in enumerate(INPUTS):
            lo=v&(ALL^x)
            hi=(v&x)>>(1<<j)
            if lo!=hi:
                a=visit(hi|(hi<<(1<<j)))
                b=visit(lo|(lo<<(1<<j)))
                return net.gate("mux",j+1,a,b)
        raise ValueError(v)
    for t in range(3281):
        net.add(t,tuple(visit(v) for v in truth(t)))
    return net


def save(net,path):
    import json
    from pathlib import Path
    root=Path(path).resolve().parent
    (root/"cache").mkdir(exist_ok=True)
    (root/"out").mkdir(exist_ok=True)
    net.write(root/"cache/net")
    s=json.dumps(net.stats(),indent=2)
    (root/"out/logic.json").write_text(s+"\n")
    print(s)
