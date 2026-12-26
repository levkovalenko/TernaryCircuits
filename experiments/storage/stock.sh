#!/usr/bin/env bash
# Same driver and inputs. Historical V58 already covers the 1000-token workload.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
unset TC17 TC40_PLAN TC_KERNEL TC_STORAGE TC_TRACE
export LD_LIBRARY_PATH="$p/build/bin" TC_LABEL=warm
sed '/ legacy /d' plan.txt >cache/stock.plan
python3 driver.py | sed 's@std::ifstream plan("plan.txt")@std::ifstream plan("cache/stock.plan")@' >cache/stock.cpp
g++ -I. -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/stock.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -ldl -o cache/stock
ldd cache/stock >cache/stock.ldd
grep -Fq "$p/build/bin/libggml-cpu.so" cache/stock.ldd
sed 's@cache/bench@cache/stock@' ../scheduler/measure.py >cache/measure.py
python3 cache/measure.py 2 "$model" cache/stock "$(wc -l <cache/stock.plan)" >out/stock.csv 2>cache/stock.log
grep -E '^(MEM|RESET|LOAD|INIT|SPAN|PAGES|STEP|START|DONE),' cache/stock.log >out/stock.log
grep -E '^(LOAD|START|DONE),' cache/stock.log
