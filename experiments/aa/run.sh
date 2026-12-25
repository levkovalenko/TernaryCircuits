#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 plan.py >out/plan.txt
python3 bench.py >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
unset LD_LIBRARY_PATH TC_TRACE
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
TC17=auto40 TC40_PLAN=cache/all.plan TC_LABEL=warm TC_KERNEL=adaptive taskset -c "${CPU:-2}" cache/bench "$model" cache/pair "$(wc -l <out/plan.txt)" >out/runs.csv 2>cache/bench.log
