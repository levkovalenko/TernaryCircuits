"""One-shot pebbling on the actual V31 DAG, plus a bounded tree traversal."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"v28"))
from logic import INPUTS,ALL,idx,truth,weights


def read_net():
    with (root.parent/"v31/cache/net").open() as f:
        n,m=map(int,f.readline().split())
        assert (n,m)==(6639,3281)
        gates={}
        for i in range(9,n+9):
            op,*args=f.readline().split()
            assert op in ("xor","step")
            gates[i]=(op,tuple(map(int,args)))
        rows=[tuple(map(int,f.readline().split())) for _ in range(m)]
        assert not f.read()
    return gates,rows


def schedule(gates,rows,order):
    # Positive events produce gates. Negative events consume all bits of
    # one address and immediately write its decoded int16 result.
    plan=[]
    used=set(range(9))
    def visit(i):
        if i not in used:
            for a in gates[i][1]:
                visit(idx(a))
            plan.append(i)
            used.add(i)
    if order=="separate":
        plan.extend(gates)
        plan.extend(~t for t in range(len(rows)))
        return plan
    if order=="eager":
        at=defaultdict(list)
        for t,row in enumerate(rows):
            at[max(8,max(map(idx,row)))].append(~t)
        plan.extend(at[8])
        for i in gates:
            plan.append(i)
            plan.extend(at[i])
        return plan
    keys={
        "address":lambda t:t,
        "reverse":lambda t:-t,
        "support":lambda t:(sum(x!=0 for x in weights(t)),t),
        "mask":lambda t:tuple(map(abs,weights(t))),
        "low_first":weights,
    }
    for t in sorted(range(len(rows)),key=keys[order]):
        for a in rows[t]:
            visit(idx(a))
        plan.append(~t)
    return plan


def replay(gates,rows,plan):
    # Pin zero and eight inputs. Recycle a slot at its last read, even
    # if this instruction is also producing a value. Fixed schedule optimum.
    def args(i):
        return rows[~i] if i<0 else gates[i][1]
    count=Counter(idx(a) for i in plan for a in args(i))
    store=[0]+INPUTS
    loc={i:i for i in range(9)}
    free=[]
    active_sum=0
    peak=0
    for i in plan:
        vals=[store[loc[idx(a)]]^(ALL if a<0 else 0) for a in args(i)]
        for a in args(i):
            u=idx(a)
            count[u]-=1
            if count[u]==0 and u>=9:
                free.append(loc.pop(u))
        if i<0:
            assert tuple(vals)==truth(~i)
        else:
            assert i not in loc
            x,y,z=vals
            val=x^y if gates[i][0]=="xor" else x^(y&(ALL^z))
            if not free:
                free.append(len(store))
                store.append(0)
            loc[i]=free.pop()
            store[loc[i]]=val
        active_sum+=len(loc)
        peak=max(peak,len(loc))
    assert len(loc)==9 and peak==len(store) and not any(count.values())
    assert sorted(plan)==list(range(-len(rows),0))+list(gates)
    return peak,round(active_sum/len(plan),2)


def tree():
    # State with K nonzero literals uses floor(log2 K)+1 active bits.
    # Parent remains live on the negative and zero edges. Tail-call the
    # final positive edge, so parent slots are then reusable.
    live=0
    gates=0
    out=[]
    def walk(k,left,pinned,t):
        nonlocal live,gates
        live=max(live,pinned+k.bit_length())
        if not left:
            out.append(t)
            return
        d=3**(left-1)
        gates+=2*(k+1).bit_length()
        walk(k+1,left-1,pinned+k.bit_length(),t-d)
        walk(k,left-1,pinned+k.bit_length(),t)
        walk(k+1,left-1,pinned,t+d)
    for top in range(8):
        walk(1,top,0,3**top)
    assert out==list(range(1,3281))
    return gates,live+9


def main():
    gates,rows=read_net()
    print("order,gates,peak_slots,bytes,mean_live_slots")
    for order in ["separate","eager","address","reverse","support","mask","low_first"]:
        peak,mean=replay(gates,rows,schedule(gates,rows,order))
        print(f"{order},{len(gates)},{peak},{16*peak},{mean}")
    operations,peak=tree()
    print(f"tree_bound,{operations},{peak},{16*peak},")


if __name__=="__main__":
    main()
