#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 bench.py >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
for v in ${VERSIONS:-42 39 25};do
    case "$v" in
        42) id=5;;
        39) id=4;;
        25) id=1;;
        *) exit 2;;
    esac
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/v"$v".plan
    date -u
    TC17=auto40 TC40_PLAN=cache/v"$v".plan taskset -c "${CPU:-2}" cache/bench "$model" cache/v"$v" "${REPEATS:-3}" >out/v"$v".csv 2>cache/v"$v".log
    date -u
done
