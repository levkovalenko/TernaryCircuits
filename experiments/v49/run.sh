#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v45/bench.py >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/bench "$model" cache/all 3 >out/runs.csv 2>cache/bench.log
