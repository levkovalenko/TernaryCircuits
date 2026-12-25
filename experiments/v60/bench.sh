#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v46/fuse.py >cache/fused.hpp
bash ../v41/local.sh "$p" bench.cpp cache/bench
taskset -c "${CPU:-2}" cache/bench >out/runs.csv
