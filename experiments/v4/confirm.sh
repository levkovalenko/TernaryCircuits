#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash check.sh
cpu=${CPU:-$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')}
dest=${1:-runs}
mkdir -p "$dest"
for seed in 1807 3178 6202; do
 taskset -c "$cpu" ./layer 60 "$seed" > "$dest/graph-$seed.csv" 2>"$dest/load-$seed.log"
 taskset -c "$cpu" ./screen 60 "$seed" > "$dest/int-$seed.csv"
done
taskset -c "$cpu" ./ablate > "$dest/ablation.csv" 2>"$dest/load-ablation.log"
python3 summary.py "$dest"
