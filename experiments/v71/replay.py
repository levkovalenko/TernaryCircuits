"""Counterfactual only. Ignore any effect of switching on cache state."""
from pathlib import Path
import csv
root=Path.cwd()
control,trial={'v71':('v46','v71'),'v72':('v57','v72')}[root.name]
with (root/'out/runs.csv').open() as f:
    rows={(r['mode'],int(r['pos'])):r for r in csv.DictReader(f)
          if r['run']=='0' and int(r['pos'])<8}
assert len(rows)==16
for mode in (control,trial):
    assert [int(rows[mode,j]['count']) for j in range(8)]==[128]*7+[104]
print('Counterfactual 7 control chunks + 1 adaptive tail. No new inference.')
print('clock control_s adaptive_s hybrid_s hybrid_over_control')
for key in ('busy','wall'):
    def cost(a,b):
        return sum(float(rows[a if j<7 else b,j][key]) for j in range(8))
    t=cost(control,control)
    h=cost(control,trial)
    print(key,f'{t:.5f} {cost(trial,trial):.5f} {h:.5f} {t/h:.6f}')
