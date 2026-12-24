#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
shopt -s nullglob
for f in v{41,42,43,44}/*.sh; do bash -n "$f"; done
python3 v41/report.py | diff -u v41/out/summary.txt -
python3 v41/sweep.py | diff -u v41/out/sweep.txt -
python3 v41/tuned.py | diff -u v41/out/tune.txt -
python3 v41/tuned.py --seven | diff -u v42/out/tune.txt -
python3 v42/report.py --plain | diff -u v42/out/resident.txt -
python3 v42/report.py | diff -u v42/out/repeat.txt -
python3 v43/identity.py | diff -u v43/out/identity.txt -
python3 v44/algebra.py | diff -u v44/out/algebra.txt -
python3 v44/report.py | diff -u v44/out/summary.txt -
v44/cache/check
python3 - <<'PY'
import csv
from pathlib import Path
from hashlib import sha256
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
old={r['logits_sha256'] for r in read('v23/out/checks.csv') if r['mode']=='vnni'}
assert len(old)==1
n=0
for label,path,expected in [('small','v42',3),('joint','v44',16),('block25','v42',3),('repeat','v42',3),('plain42','v42',3),('plain25','v42',3)]:
    folder='v44' if label in ('small','joint') else 'v42'
    fname='checks.csv' if label in ('small','joint') else f'{label}-checks.csv'
    rows=read(f'{path}/out/{fname}')
    assert len(rows)==expected
    for i,r in enumerate(rows):
        h=sha256()
        for j in range(7):
            b=Path(f"{folder}/cache/{label}-{i}-{j}.bin").read_bytes()
            assert len(b)==248320*4
            h.update(b)
            n+=1
        assert h.hexdigest()==r['logits_sha256'] and h.hexdigest() in old
hashes={}
for folder,series,count in [('v41','hybrid39',15),('v41','block',15),('v41','tune',9),('v42','tune',9)]:
    rows=read(f'{folder}/out/{series}.csv')[2:]
    assert len(rows)==2*count
    for i in range(count):
        for j in (0,1):
            b=Path(f'{folder}/cache/{series}-{i}-{j}.bin').read_bytes()
            assert len(b)==248320*4
            k=rows[2*i]['count'],j
            assert hashes.setdefault(k,b)==b
            n+=1
assert n==313
print("Verified",n,"logit vectors")
PY
