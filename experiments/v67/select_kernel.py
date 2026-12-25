"""Generate one prefill kernel, selecting on the weighted time of the full 1000-token workload."""
from pathlib import Path
import re
import sys
import subprocess
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v66.report import score
code=subprocess.check_output([sys.executable,root/'make.py'],text=True)
options=dict(re.findall(r'\{"(\w+)",(ref66|tensor6[67]<[^>]+>)\}',code))
assert len(options)==9
times=score(root,list(options))
weighted={k:times[104][k]+7*times[128][k] for k in options}
for k in sorted(weighted,key=weighted.get):
    print(k,f'{weighted[k]:.4f}')
winner=min((k for k in options if k!='v46'),key=weighted.get)
print('challenger',winner,options[winner])
