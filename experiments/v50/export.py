"""Export the matched activation vectors for the projection benchmark."""
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v51.delta import inputs
from v25.report import read
x=dict(inputs())
with (root/'cache/shared.bin').open('wb') as f:
    for r in read(root/'out/pairs.csv'):
        p="blk."+r['layer']+"."
        a,b=('attn_k','attn_v') if r['pair']=='kv' else ('ffn_gate','ffn_up')
        q=x[p+a+'.weight']
        assert np.array_equal(q,x[p+b+'.weight'])
        assert q.shape[0]>=16 and q.shape[1]==160 and q.dtype.itemsize==34
        f.write(q[:16].tobytes())
