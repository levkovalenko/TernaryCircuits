#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
bash ../v41/local.sh "$p" bandwidth.cpp cache/bandwidth
taskset -c "${CPU:-2}" cache/bandwidth >out/bandwidth.csv
python3 bandwidth.py | tee out/bandwidth.txt
