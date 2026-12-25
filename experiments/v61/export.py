"""One real projection per shape, with matching V48 Q8 traces."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v51.delta import inputs

trace = dict(inputs())
seen = set()
with open('cache/inputs','wb') as out, open('cache/selected','w') as selected:
    for line in open('cache/manifest'):
        name,rows,ng,offset,nnz = line.split()
        if (rows,ng) in seen:
            continue
        seen.add((rows,ng))
        q = trace[name]
        assert q.shape==(64,int(ng)*4)
        out.write(q.tobytes())
        selected.write(line)
assert len(seen)==8
