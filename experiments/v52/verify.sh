#!/usr/bin/env bash
# No model or private dumps required.
set -euo pipefail
cd "$(dirname "$0")"/..
for f in v{48,49,50,51,52}/*.sh; do
    if [[ -f $f ]]; then bash -n "$f"; fi
done
check_report(){
    local script=$1 output=$2
    python3 "$script" | diff -u "$output" -
}
check_report v48/report.py v48/out/summary.txt
check_report v49/report.py v49/out/summary.txt
check_report v49/compare.py v49/out/replay.txt
check_report v50/analyze.py v50/out/summary.txt
check_report v50/kernels.py v50/out/kernels.txt
check_report v51/delta.py v51/out/summary.txt
check_report v52/bounds.py v52/out/summary.txt
python3 - <<'PY'
import csv
from pathlib import Path
def read(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))
direct=sum(int(r['nnz'])-int(r['active']) for r in read('v17/out/matrices.csv'))
saving=sum(int(r['ideal_saved']) for r in read('v50/out/pairs.csv'))
assert (direct,saving,direct-saving)==(16413170801,2260447600,14152723201)
print('Reports v48-v52 agree with the recorded measurements.')
PY
