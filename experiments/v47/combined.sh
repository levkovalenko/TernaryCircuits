#!/usr/bin/env bash
# Independent V45-style forward pass, no snapshot or extra buffer for weights.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v45/bench.py >cache/combined.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/combined.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/combined
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=b32F taskset -c "${CPU:-2}" cache/combined "$model" cache/combined 1 >out/combined.csv 2>cache/combined.log
python3 combined.py --collect | tee out/combined.txt
