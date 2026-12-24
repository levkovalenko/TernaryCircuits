#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
python3 export.py
bash ../v41/local.sh "$p" bench.cpp cache/bench
taskset -c "${CPU:-2}" cache/bench "$model" <cache/manifest >out/kernels.csv
python3 kernels.py | tee out/kernels.txt
