from pathlib import Path
from statistics import median
import csv
root=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

# Exact division in each of the three quotient stages, including gaps.
for s,m,k,r,b in [(6565,654222,32,6560,19682),(6561,20457,27,6560,2),(81,6473,19,80,80)]:
    error=m*s-(1<<k)
    assert error>=0 and m*r+error*b<1<<k
    assert (s*b+r)<1<<27
    print('quotient',s,'remainder bound',m*r+error*b,'limit',1<<k)

bench=read(root/'out/bench.csv')
assert len(bench)==144
matrices=list(dict.fromkeys(r['matrix'] for r in bench))
assert len(matrices)==8
print('median wall milliseconds per call')
print('name control scalar tile scalar_over_tile tile_over_control')
for name in matrices:
    series=[r for r in bench if r['matrix']==name]
    assert len(series)==18
    modes=['control','v74','tile']
    for i,r in enumerate(series):
        j,p=divmod(i,3)
        assert (r['round'],r['position'],r['kernel'])==(str(j),str(p),modes[(j+(p if j<3 else 2-p))%3])
    a,b,c=[median(1e3*float(r['wall_s'])/int(r['repeats']) for r in series if r['kernel']==tag) for tag in modes]
    print(name,*(f'{v:.5f}' for v in (a,b,c,b/c,c/a)))
print('bench major faults',sum(int(r['majflt']) for r in bench))

print('401 projections in two passes, median seconds per step and ratio to control')
manifest={r['name']:int(r['rows']) for r in read(root.parent/'v17/out/matrices.csv')}
order=[r['name'] for r in read(root.parent/'v48/out/profile.csv')]
assert len(order)==401 and set(order)==manifest.keys()
print('elements checked',sum(manifest.values())*24)
for half in (0,1):
    hashes=[s.split() for s in (root/f'out/hashes{half}.txt').read_text().splitlines()]
    assert len(hashes)==24 and len({d for d,_ in hashes})==24
    assert all(len(d)==64 and f==f'{i+32}.bin' for i,(d,f) in enumerate(hashes))
for mode,width in [('control',5999616000),('tile',5401113474)]:
    parts=[read(root/f'out/{mode}{i}.csv') for i in (0,1)]
    for rows,names in zip(parts,[order[:200],order[200:]]):
        assert len(rows)==6
        for j,r in enumerate(rows):
            assert r['mode']==mode and list(map(int,[r[k] for k in ('round','first','steps','outputs')]))==[j,32+4*j,4,sum(manifest[n] for n in names)]
    for j in range(6):
        assert sum(int(rows[j]['weights']) for rows in parts)==width
    cpu,wall=[median(sum(float(rows[j][k]) for rows in parts)/4 for j in range(6)) for k in ('busy_s','wall_s')]
    if mode=='control': base=(cpu,wall)
    print(mode,'cpu',round(cpu,6),round(cpu/base[0],5),'wall',round(wall,6),round(wall/base[1],5),
          'major faults',sum(int(r['majflt']) for rows in parts for r in rows))
