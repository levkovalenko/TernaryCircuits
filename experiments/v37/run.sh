#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
for m in mix37 vnni fast35; do
    TC17="$m" taskset -c "${CPU:-2}" cache/bench "$model" cache/"$m" 3 >out/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py | tee out/summary.txt
