#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
TC17=vnni taskset -c "${CPU:-2}" cache/bench "$model" cache/a 4 vnni share solo block \
 vnni share block solo   share solo vnni block   solo block share vnni   block vnni solo share \
 solo block share vnni   block vnni solo share   vnni share block solo   share solo vnni block \
 >out/a.csv 2>cache/a.log
python3 report.py --collect | tee out/summary.txt
