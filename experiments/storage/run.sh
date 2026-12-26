#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
mode=$4
cd "$(dirname "$0")"
mkdir -p cache out
unset LD_LIBRARY_PATH TC_TRACE
export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_LABEL=warm TC_STORAGE="$mode"
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
if [[ ! -x cache/bench || driver.py -nt cache/bench || observe.hpp -nt cache/bench ]]; then
    python3 driver.py >cache/bench.cpp
    g++ -I. -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" \
      -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -ldl -o cache/bench
fi
lib="$p/build/bin"
if [[ $mode != leader ]]; then
    lib="$PWD/cache/lib"
    export LD_LIBRARY_PATH="$lib:$p/build/bin"
fi
ldd cache/bench >"cache/$name.ldd"
grep -Fq "$lib/libggml-cpu.so" "cache/$name.ldd"
python3 ../scheduler/measure.py 2 "$model" "cache/$name" "$(wc -l <plan.txt)" >"out/$name.csv" 2>"cache/$name.log"
grep -E '^(MEM|RESET|LOAD|INIT|SPAN|PAGES|STEP|STORE|BANK|FREE|START|DONE|TOP|WBUF),' "cache/$name.log" >"out/$name.log"
grep -E '^(LOAD|START|DONE),' "cache/$name.log"
