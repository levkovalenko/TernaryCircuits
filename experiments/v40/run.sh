#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 solve.py
for m in auto40 compact free; do
    TC17=auto40 TC40_PLAN="out/$m.plan" taskset -c "${CPU:-2}" ../v39/cache/bench "$model" cache/"$m" 3 >out/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py | tee out/summary.txt
