#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
model=../v17/cache/model.gguf
python3 ../v28/manifest.py "$model" >cache/manifest
python3 - <<'PY' >cache/order
import csv
rows={r.split()[0]:r.strip() for r in open('cache/manifest')}
names=[r['name'] for r in csv.DictReader(open('../v48/out/profile.csv'))]
assert len(names)==401 and set(names)==rows.keys()
for name in names: print(rows[name])
PY
bash ../v41/local.sh "$p" replay.cpp cache/replay
for half in 0 1; do
    for mode in control tile; do
        taskset -c "${CPU:-2}" cache/replay "$model" "$mode" "$half" <cache/order >out/"$mode$half".csv
        sha256sum cache/"$mode"-*.bin | sed "s@cache/$mode-@@" >cache/hashes
        if [ "$mode" = control ]; then
            cp cache/hashes out/hashes"$half".txt
        else
            diff -u out/hashes"$half".txt cache/hashes
        fi
        rm cache/"$mode"-*.bin
    done
done
