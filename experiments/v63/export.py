from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v51.delta import inputs

trace = dict(inputs())
by_name = {line.split()[0]:line for line in open('cache/manifest')}
with open('cache/inputs','wb') as f, open('cache/selected','w') as selected:
    for layer in range(32):
        name = f'blk.{layer}.ffn_gate.weight'
        q = trace[name]
        assert q.shape==(64,160)
        f.write(q.tobytes())
        selected.write(by_name[name])
