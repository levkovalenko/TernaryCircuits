#!/usr/bin/env bash
# Independent reload to check the major page faults seen in the first VNNI run.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
TC17=vnni taskset -c "${CPU:-2}" cache/bench "$model" cache/repeat 3 >out/repeat.csv 2>cache/repeat.log
python3 report.py repeat --collect | tee out/repeat.txt
