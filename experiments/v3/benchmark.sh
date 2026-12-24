#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CPU=${CPU:-$(python -c 'import os;print(min(os.sched_getaffinity(0)))')}
bash build.sh
for seed in 41 73 113; do
  taskset -c "$CPU" ./measure 21 "$seed" > "results/run-$seed.csv"
done
python stats.py results/run-*.csv > results/summary.txt
cat results/summary.txt
