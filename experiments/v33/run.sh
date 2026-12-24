#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
TC17=arith8 taskset -c "${CPU:-2}" cache/bench "$model" cache/a 3 arith8 stream32 split33 \
     arith8 stream32 split33   stream32 split33 arith8   split33 arith8 stream32 >out/a.csv 2>cache/a.log
python3 report.py --collect | tee out/summary.txt
