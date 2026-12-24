#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 bench.py >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
for mode in hybrid39 block;do
    if [[ $mode == block ]]; then
        TC17=auto40 TC40_PLAN=../v40/out/block.plan taskset -c "${CPU:-2}" cache/bench "$model" cache/"$mode" 3 >out/"$mode".csv 2>cache/"$mode".log
    else
        TC17=hybrid39 taskset -c "${CPU:-2}" cache/bench "$model" cache/"$mode" 3 >out/"$mode".csv 2>cache/"$mode".log
    fi
done
python3 report.py --collect | tee out/summary.txt
