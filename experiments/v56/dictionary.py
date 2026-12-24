"""Per-window dictionaries of signed prefixes that are actually used."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v53'))
from circuit import Circuit, run


def solve(w,width):
    circuit = Circuit()
    outputs = []
    for row in w.tolist():
        vector = [j*s for j,s in enumerate(row,1)]
        chunks = [circuit.total(vector[i:i+width],reuse=True)
                  for i in range(0,len(row),width)]
        outputs.append(circuit.total(chunks))
    return circuit.check(w,outputs)


if __name__=='__main__':
    run([2,3,4,5,6,8,16,32],solve)
