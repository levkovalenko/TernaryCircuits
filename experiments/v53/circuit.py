"""Signed 1-based wire IDs. A zero wire and sign changes are free."""
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

home = Path(__file__).resolve().parent


class Circuit:
    def __init__(self):
        self.nodes = []
        self.table = {}

    def add(self, a, b, reuse=False):
        if not a or not b:
            return a or b
        if reuse:
            if abs(a)>abs(b):
                a,b = b,a
            sign = 1 if a>0 else -1
            key = sign*a,sign*b
            if key not in self.table:
                self.table[key] = self.add(*key)
            return sign*self.table[key]
        self.nodes.append((a,b))
        return 32+len(self.nodes)

    def total(self, terms, reuse=False):
        a = 0
        for b in terms:
            a = self.add(a,b,reuse)
        return a

    def check(self, weights, outputs):
        basis = np.zeros((33+len(self.nodes),32),dtype=np.int32)
        basis[1:33] = np.eye(32,dtype=np.int32)
        def value(x):
            return basis[x] if x>=0 else -basis[-x]
        for i,(a,b) in enumerate(self.nodes,33):
            assert abs(a)<i and abs(b)<i
            basis[i] = value(a)+value(b)
        assert np.array_equal([value(x) for x in outputs],weights)
        return len(self.nodes)


def run(variants, solve):
    panels = np.load(home/'cache/panels.npy')
    with open(home/'out/sample.csv') as f:
        manifest = list(csv.DictReader(f))
    assert panels.shape==(len(manifest),64,32)==(321,64,32)
    rows = []
    for i,w in enumerate(panels):
        assert sha256(w.tobytes()).hexdigest()==manifest[i]['sha256']
        record = dict(id=i,direct=int(np.maximum(0,np.count_nonzero(w,axis=1)-1).sum()))
        for variant in variants:
            cost = solve(w,variant)
            record[str(variant)] = cost
        record['oracle'] = min(record[str(k)] for k in variants)
        rows.append(record)
    with open('out/costs.csv','w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary(rows)


def summary(rows):
    direct = sum(int(r['direct']) for r in rows)
    print('variant additions saved_pct wins_vs_direct')
    for key in list(rows[0])[1:]:
        cost = sum(int(r[key]) for r in rows)
        print(key,cost,f'{100*(1-cost/direct):.3f}',sum(int(r[key])<int(r['direct']) for r in rows))


if __name__=='__main__':
    with open('out/costs.csv') as f:
        summary(list(csv.DictReader(f)))
