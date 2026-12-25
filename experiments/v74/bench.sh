#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
model=../v17/cache/model.gguf
python3 ../v28/manifest.py "$model" >cache/manifest
python3 inputs.py >cache/eight
bash ../v41/local.sh "$p" bench.cpp cache/bench
taskset -c "${CPU:-2}" cache/bench "$model" <cache/eight >out/bench.csv
