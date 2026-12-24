"""One LUT3 per new nontrivial output, using old and new lower bits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v28"))
from logic import Net,weights,save,idx,truth,ALL

class Counter(Net):
    def step(self,prev,bit):
        old=[self.val(i) for i in prev]
        new=[]
        for j in range(4):
            if j==0:
                u=self.gate("xor",prev[0],bit)
            else:
                # Carry into j iff the preceding bit changed from one to zero.
                a,b,c=prev[j],prev[j-1],new[-1]
                v=old[j]^(old[j-1]&(ALL^self.val(c)))
                u=self.known(v)
                if u is None:
                    u=len(self.values)
                    self.values.append(v)
                    self.ids[v]=u
                    self.gates[u]=("step",a,b,c)
            new.append(u)
        return tuple(new)


def optimal():
    net=Counter()
    root={0:(0,0,0,0)}
    depth={i:0 for i in range(9)}
    for t in sorted(range(1,3281),key=lambda t:sum(w!=0 for w in weights(t))):
        w=weights(t)
        candidates=[]
        for i,s in enumerate(w):
            if not s:
                continue
            p=t-s*3**i
            if p<0:
                continue
            prev=root[p]
            d=[]
            for j,v in enumerate(truth(t)):
                u=net.known(v)
                if u is not None:
                    level=depth[idx(u)]
                elif j==0:
                    level=1+depth[idx(prev[0])]
                else:
                    level=1+max(depth[idx(prev[j])],depth[idx(prev[j-1])],d[-1])
                d.append(level)
            candidates.append((max(d),sum(d),i,p,d))
        _,_,i,p,d=min(candidates)
        bit=i+1 if w[i]>0 else ~(i+1)
        root[t]=net.step(root[p],bit)
        for u,level in zip(root[t],d):
            depth[idx(u)]=level
    for t in range(3281):
        net.add(t,root[t])
    stats=net.stats()
    assert stats["gates"]==stats["distinct_outputs"]==6639
    return net

if __name__=="__main__":
    save(optimal(),__file__)
