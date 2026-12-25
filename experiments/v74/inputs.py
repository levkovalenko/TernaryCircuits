from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from v51.delta import inputs
q={name:frame[0].tobytes() for name,frame in inputs()}
shapes=set()
with open('cache/q.bin','wb') as out:
    for row in Path('cache/manifest').read_text().splitlines():
        name,m,g,_,_=row.split()
        if (m,g) in shapes: continue
        shapes.add((m,g))
        print(row)
        out.write(q[name])
assert len(shapes)==8
