#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p cache out
python3 ../v17/fetch.py "$model"
python3 plans.py --collect --model "$model"
bash build.sh "$p"
taskset -c 2 cache/bench time >out/runs.csv 2>out/process.txt
python3 certificate.py --collect --executable
python3 report.py --collect >RESULTS.md
