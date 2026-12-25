#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
python3 ../v28/manifest.py "$model" >cache/manifest
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
python3 widen.py "$p"
bash ../v41/local.sh "$p" "$PWD/sweep.cpp" cache/sweep
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/sweep "$model" <cache/manifest >out/sweep.csv 2>cache/sweep.log
