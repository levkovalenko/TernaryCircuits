#!/usr/bin/env bash
# Two uniform routes, to compare 5-token blocks independent of the planner.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
for m in block again; do
    i=1
    if [[ $m == again ]]; then i=4; fi
    awk -v id="$i" '{print $1,$2,id}' out/auto40.plan >out/"$m".plan
    TC17=auto40 TC40_PLAN="out/$m.plan" taskset -c "${CPU:-2}" ../v39/cache/bench "$model" cache/"$m" 3 >out/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py --controls | tee out/controls.txt
