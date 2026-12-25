#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v28/manifest.py "$model" >cache/manifest
python3 export.py
for steps in 8 64; do
    metrics=runs
    if [[ $steps == 64 ]]; then metrics=long; fi
    printf '#define MAX_STEPS %d\n#include "../order.cpp"\n' "$steps" >cache/driver.cpp
    bash ../v41/local.sh "$p" cache/driver.cpp cache/bench
    taskset -c "${CPU:-2}" cache/bench "$model" <cache/selected >out/"$metrics".csv
done
