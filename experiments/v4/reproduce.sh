#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash check.sh
python3 prepare.py
export CPU=${CPU:-$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')}
mkdir -p runs
taskset -c "$CPU" ./screen >runs/screen.csv
taskset -c "$CPU" ./fp >runs/fp.csv
bash confirm.sh runs
