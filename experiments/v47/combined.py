"""One fresh end-to-end pass with fused prefill and the v42 single-token path."""
import hashlib
import sys
from report import cache, out, read, root, write, phase
rows=read(out/'combined.csv')
assert len(rows)==26
rows=rows[2:]
ref=[r for r in read(root.parent/'v45/out/checks.csv') if r['version']=='v42' and r['run']=='0']
assert len(ref)==24
collect='--collect' in sys.argv
if collect:
    log=(cache/'combined.log').read_text()
    assert log.count('TC39 calls=401')==26
    assert (cache/'combined.ids').read_bytes()==(root.parent/'v45/out/prompt.ids').read_bytes()
    assert (cache/'combined-0.txt').read_bytes()==(root.parent/'v45/out/greedy.txt').read_bytes()
    peak=next(s.split(',')[2] for s in log.splitlines() if s.startswith('PEAK_KIB,'))
else:
    saved=read(out/'combined-checks.csv')
    peak=saved[0]['peak_kib']
print('peak RSS KiB',peak)
checks=[]
for i,(r,control) in enumerate(zip(rows,ref)):
    assert int(r['pos'])==i and r['top']==control['top'] and r['run']=='0'
    assert int(r['count'])==(128 if i<8 else 1)
    assert r['input']==('-1' if i<8 else ref[i-1]['top'])
    if collect:
        digest=hashlib.sha256((cache/f'combined-0-{i}.bin').read_bytes()).hexdigest()
    else:
        digest=saved[i]['sha256']
    assert digest==control['sha256']
    checks.append(dict(pos=i,sha256=digest,peak_kib=peak))
if collect:
    write(out/'combined-checks.csv',checks)
else:
    assert len(saved)==24
print('24 logit vectors equal v45')
for stage,part in [('prefill',rows[:8]),('decode',rows[8:])]:
    t=phase(stage,0,'b32F',part)
    print(stage,*(f'{k}={t[k]:.4f}' for k in ('busy','wall','active_tps','wall_tps','steal')), 'faults',t['major'])
print('total busy,wall',*(round(sum(float(r[k]) for r in rows),4) for k in ('busy','wall')))
