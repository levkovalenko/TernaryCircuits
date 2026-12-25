#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
src=$(dirname "$(realpath "$0")")
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
bash ../v41/local.sh "$p" "$src/sweep.cpp" cache/sweep
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/sweep "$model" <cache/manifest >out/sweep.csv 2>cache/sweep.log
