#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
TC17=arith8 taskset -c "${CPU:-2}" cache/bench "$model" cache/a 2 arith8 lut31 \
    arith8 lut31  lut31 arith8  arith8 lut31 >out/a.csv 2>cache/a.log
python3 report.py --collect | tee out/summary.txt
