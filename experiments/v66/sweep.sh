#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
python3 export.py
python3 ../v46/fuse.py >cache/fused.hpp
bash ../v41/local.sh "$p" sweep.cpp cache/sweep
taskset -c "${CPU:-2}" cache/sweep "$model" <cache/selected >out/runs.csv
