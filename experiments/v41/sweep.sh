#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
echo 'bebb8f2fbc155f5d84afa3d5167b5a575d7fb4853d390556a4eb9f576096fc42  ../v4/gate.bin'|sha256sum -c -
bash local.sh "$p" sweep.cpp cache/sweep
taskset -c "${CPU:-2}" cache/sweep >out/sweep.csv
python3 sweep.py|tee out/sweep.txt
