"""Audit each of three layouts and all resumed logits."""
from report import cache,out,root,sys,read,write,phase,show,hashlib
collect='--collect' in sys.argv
control=[r for r in read(root.parent/'v45/out/checks.csv') if r['version']=='v42' and r['run']=='0']
weights=read(root.parent/'v17/out/matrices.csv')
checks,phases=[],[]
if not collect: saved=read(out/'replay-checks.csv')
for name,route,width in [('v39',4,28),('v49',5,28),('v42',6,30)]:
    rows=read(out/f'{name}.csv')
    assert len(rows)==66 and all(r['run']=='-1' for r in rows[:2])
    if collect:
        log=(cache/f'{name}.log').read_text()
        assert log.count('TC39 calls=401')==66
        packed=[s.split("PACK39,")[1].split(',') for s in log.splitlines() if 'PACK39,' in s]
        assert sorted(packed)==sorted([r['name'],str(route),str(width*int(r['rows'])*int(r['groups']))] for r in weights)
    for i,r in enumerate(rows[2:]):
        run,j=divmod(i,16)
        pos=j+8
        assert (r['run'],r['pos'],r['count'])==(str(run),str(pos),'1')
        assert r['input']==control[pos-1]['top'] and r['top']==control[pos]['top']
        if collect:
            digest=hashlib.sha256((cache/f'{name}-{run}-{pos}.bin').read_bytes()).hexdigest()
        else: digest=saved[len(checks)]['sha256']
        assert digest==control[pos]['sha256']
        checks.append(dict(version=name,run=run,pos=pos,sha256=digest))
        if j==15: phases.append(phase(name,run,'decode',rows[i-13:i+3]))
    show(phases,name)
assert len(checks)==192 and all(r['tokens']==16 for r in phases)
assert len({r['core'] for v in ('v39','v49','v42') for r in read(out/f'{v}.csv')})==1
print('192 replay vectors equal v45')
for name,data in [('replay-checks',checks),('replay-phases',phases)]:
    path=out/f'{name}.csv'
    if collect: write(path,data)
    else: assert read(path)==[{k:str(v) for k,v in row.items()} for row in data]
