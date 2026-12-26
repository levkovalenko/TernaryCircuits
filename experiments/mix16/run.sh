#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
p=$(realpath ../v17/cache/leader)
model=$(realpath ../v17/cache/model.gguf)
mkdir -p cache out
unset LD_LIBRARY_PATH TC_TRACE TC17 TC40_PLAN TC_KERNEL TC_STORAGE
export TC_LABEL=warm
case $label in
  stock|stockend) p=$(realpath ../v58/cache/prism);;
  ref[01]|C[0-3]|A[0-3]|B[0-3]|AB[0-3])
    awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
    cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
    export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_STORAGE=${label%?};;
  *) exit 2;;
esac
lib="$p/build/bin"
if [[ $label != stock* && $label != ref* ]];then lib="$PWD/cache/lib";fi
export LD_LIBRARY_PATH="$lib:$p/build/bin"
if [[ $label != stock* ]]; then export LD_LIBRARY_PATH="$PWD/cache/backing:$LD_LIBRARY_PATH"; fi
python3 plan.py "$label" >cache/current.plan
if [[ ! -x cache/bench || driver.py -nt cache/bench ]];then
    python3 driver.py >cache/bench.cpp
    g++ -I../storage -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" \
      -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -ldl -o cache/bench
fi
ldd cache/bench >"cache/$label.ldd"
grep -Fq "$lib/libggml-cpu.so" "cache/$label.ldd"
if [[ $label != stock* ]];then grep -Fq "$PWD/cache/backing/libggml-base.so" "cache/$label.ldd";fi
python3 ../scheduler/measure.py 2 "$model" "cache/$label" "$(wc -l <cache/current.plan)" >"cache/$label.csv" 2>"cache/$label.log"
grep -E '^(ARENA|MEM|RESET|LOAD|INIT|PAGES|STEP|BANK|FREE|START|DONE),' "cache/$label.log" >"out/$label.log"
cp "cache/$label.csv" "out/$label.csv"
grep -E '^(LOAD|START|DONE),' "out/$label.log"
