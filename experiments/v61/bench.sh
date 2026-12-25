#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v28/manifest.py "$model" >cache/manifest
python3 export.py
bash ../v41/local.sh "$p" bench.cpp cache/bench
taskset -c "${CPU:-2}" cache/bench "$model" <cache/selected >out/runs.csv
