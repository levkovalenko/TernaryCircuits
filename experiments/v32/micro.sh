#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash test.sh
python3 micro.py >cache/micro.cpp
g++ -std=c++17 -O3 -march=native -Icache -I. -I../v31 cache/micro.cpp -o cache/micro
taskset -c "${MICRO_CPU:-4}" cache/micro >out/micro.csv
