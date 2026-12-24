"""Generate exact AIG/XAG/LUT3 counters with identical output encoding."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v28"))
from logic import Net,weights,save


def build(basis,order="fifo"):
    assert basis in ("aig","xag","lut3") and order in ("fifo","stack","split")
    net=Net()
    def mul(a,b):
        return net.gate("and",a,b)
    def either(a,b):
        return ~mul(~a,~b)
    def xor(a,b):
        if basis=="aig":
            return mul(either(a,b),~mul(a,b))
        return net.gate("xor",a,b)
    def compress(a,b,c):
        if basis=="lut3":
            return net.gate("par",a,b,c),net.gate("maj",a,b,c)
        p=xor(a,b)
        return xor(p,c),either(mul(a,b),mul(p,c))
    for t in range(3281):
        col=[(i+1 if w>0 else ~(i+1)) for i,w in enumerate(weights(t)) if w]
        result=[]
        for _ in range(4):
            carry=[]
            while len(col)>1:
                if order=="split" and len(col)>=4:
                    part=[col.pop(0),col.pop(len(col)//2),col.pop()]
                else:
                    part,col=col[:3],col[3:]
                s,c=compress(*part, *([0] if len(part)==2 else []))
                if order=="stack":
                    col.insert(0,s)
                else:
                    col.append(s)
                carry.append(c)
            result.append(col[0] if col else 0)
            col=carry
        assert not col
        net.add(t,tuple(result))
    return net


def choose(basis,path):
    import csv
    root=Path(path).resolve().parent
    (root/"out").mkdir(exist_ok=True)
    records=[]
    best=None
    for order in ["fifo","stack","split"]:
        trial=build(basis,order)
        r=dict(order=order,**trial.stats())
        records.append(r)
        score=(r["gates"],r["depth"])
        if best is None or score<best[0]:
            best=(score,trial)
    with (root/"out/search.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    save(best[1],path)
