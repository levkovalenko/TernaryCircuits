#!/usr/bin/env bash
# Recovery only if Prism was interrupted immediately after six complete tasks.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
unset TC17 TC40_PLAN TC_KERNEL TC_EPOCH LD_LIBRARY_PATH
sha256sum -c frozen.sha256
test "$(grep -c '^PEAK,' cache/stock/log)" == 6
test "$(tail -1 cache/stock/log)" = 'START,loop_prism_prefill,0'
if ! test -f out/part1.csv; then
    cp out/stock.csv out/part1.csv
    grep -E '^(START|STEP|PEAK),|^[0-9a-f]{64}  cache/' cache/stock/log >out/part1.txt
fi
! grep -q '^loop_' out/part1.csv
mkdir -p cache/retry/cache/stock
tail -n 2 inputs.txt >cache/retry/inputs.txt
# Only change the end-of-input count check. Task index shifted by six, preserving parity.
sed 's/if(seen!=(legacy?1:8))/if(seen!=(legacy?1:2))/' cache/stock/main.cpp >cache/retry/main.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/retry/main.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/retry/bench
(
    cd cache/retry
    TC_LABEL=stock taskset -c "${CPU:-2}" ./bench "$model" cache/stock 1 >../../out/part2.csv 2>log
)
grep -E '^(START|STEP|PEAK),|^[0-9a-f]{64}  cache/' cache/retry/log >out/part2.txt
cp cache/retry/cache/stock/{*.bin,pieces.tsv} cache/stock/
{ cat out/part1.csv; tail -n +4 out/part2.csv; } >out/stock.csv
{ head -n -1 out/part1.txt; cat out/part2.txt; } >out/stock.txt
