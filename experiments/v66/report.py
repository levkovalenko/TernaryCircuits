"""Score templates by weighted wall medians on seven projection shapes."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median
import sys
import re
root=Path(__file__).resolve().parent

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def score(root=root,methods=None):
    data=read(root/'out/runs.csv')
    methods=methods or re.findall(r'\{"(\w+)",(?:ref66|tensor66)',(root/'sweep.cpp').read_text())
    dims={r['name']:(r['rows'],r['groups']) for r in read(root.parent/'v17/out/matrices.csv')}
    tail={'output.weight',*(f'blk.63.ffn_{k}.weight' for k in ('down','up','gate'))}
    weights=Counter(dims[k] for k in dims if k not in tail)
    matrices=list(dict.fromkeys(r['matrix'] for r in data))
    assert len(matrices)==7 and set(weights)=={dims[k] for k in matrices}
    assert len(data)==7*2*3*9 and len(methods)==9 and sum(weights.values())==397
    print('major faults',sum(int(r['majflt']) for r in data))
    totals={}
    for n in (104,128):
        scores=Counter()
        for matrix in matrices:
            chunk=[r for r in data if r['matrix']==matrix and int(r['tokens'])==n]
            assert len(chunk)==27
            for i,r in enumerate(chunk):
                rnd,j=divmod(i,9)
                assert (int(r['round']),int(r['position']),r['mode'])==(rnd,j,methods[(j*5+rnd*3)%9])
            for mode in methods:
                rows=[r for r in chunk if r['mode']==mode]
                assert len(rows)==3
                scores[mode]+=weights[dims[matrix]]*median(float(r['wall_s'])/int(r['repeats']) for r in rows)
        print(n,'tokens, projection-only estimate, wall seconds')
        for mode in sorted(scores,key=scores.get):
            print(mode,f'{scores[mode]:.4f}',f"{scores['v46']/scores[mode]:.4f}x")
        totals[n]=scores
    return totals

if __name__=='__main__':
    score()
