#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 measure.py "$model" --cpu "${CPU:-2}"
python3 monitor.py &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python3 repeat.py "$model"
wait "$monitor"
trap - EXIT
python3 pressure.py | tee out/pressure.txt
python3 compare.py
python3 report.py | tee out/summary.txt
