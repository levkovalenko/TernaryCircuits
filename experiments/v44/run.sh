#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache ../v42/out ../v43/out
for m in small joint; do
    id=6
    count=4
    unset TC_SMALL
    if [[ $m == small ]]; then id=5; count=3; export TC_SMALL=1; fi
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/"$m".plan
    TC17=auto40 TC40_PLAN="cache/$m.plan" taskset -c "${CPU:-2}" cache/bench "$model" cache/"$m" "$count" >cache/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py |tee out/summary.txt
