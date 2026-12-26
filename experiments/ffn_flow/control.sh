#!/usr/bin/env bash
# Unmodified V71 + V42, separate process. Keep a single ID stream per process.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
cd "$(dirname "$0")"
mkdir -p out cache
unset LD_LIBRARY_PATH TC_TRACE TC_FFN
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_LABEL=warm
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
echo "0 cal legacy 1000 0 leader 1" >out/plan.txt
cp out/plan.txt "out/$name.plan"
python3 ../aa/bench.py >cache/control.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/control.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
ldd cache/bench >"cache/$name.ldd"
grep -Fq "$p/build/bin/libggml-cpu.so" "cache/$name.ldd"
python3 ../scheduler/measure.py 2 "$model" "cache/$name" 1 >"out/$name.csv" 2>"cache/$name.log"
grep -E '^(LOAD|START|DONE),' "cache/$name.log"
