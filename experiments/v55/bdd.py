"""Signed decision diagram over 5 address bits. Compile to linear forms."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v53'))
from circuit import Circuit, run


def solve(w,rotation):
    order = [(j+rotation)%5 for j in reversed(range(5))]
    nodes = [None,None]  # terminal 0 and terminal +1 (or -1 by sign)
    table = {}
    circuit = Circuit()

    def branch(depth,a,b):
        if a==b:
            return a
        sign = 1 if (a or b)>0 else -1
        key = depth,a*sign,b*sign
        if key not in table:
            table[key] = len(nodes)
            nodes.append(key)
        return sign*table[key]

    def build(row,depth=0,base=0):
        if depth==5:
            return row[base]
        return branch(depth,build(row,depth+1,base),
                      build(row,depth+1,base+(1<<order[depth])))

    memo = {}
    def emit(node,depth=0,base=0):
        if not node:
            return 0
        if node<0:
            return -emit(-node,depth,base)
        if depth==5:
            assert node==1
            return base+1
        key = node,depth,base
        if key not in memo:
            a = b = node
            if node>1:
                level,left,right = nodes[node]
                assert level>=depth
                if level==depth:
                    a,b = left,right
            x = emit(a,depth+1,base)
            y = emit(b,depth+1,base+(1<<order[depth]))
            memo[key] = circuit.add(x,y,reuse=True)
        return memo[key]

    outputs = [emit(build(row)) for row in w.tolist()]
    return circuit.check(w,outputs)


if __name__=='__main__':
    run(range(5),solve)
