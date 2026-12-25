#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
unset LD_LIBRARY_PATH
python3 prepare.py "$p" "${@:3}"
export LD_LIBRARY_PATH="$PWD/cache/leader_trace:$p/build/bin"
g++ -I. -rdynamic -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
ldd cache/bench >cache/libs
grep -Fq "$PWD/cache/leader_trace/libggml-cpu.so" cache/libs
grep -Fq "$p/build/bin/libllama.so" cache/libs
if [[ ${BUILD_ONLY:-0} == 1 ]]; then exit 0; fi
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_LABEL=check \
    taskset -c "${CPU:-2}" cache/bench "$model" cache/probe 1 >out/calls.csv 2>cache/log
grep -E '^(PEAK|BACKING),' cache/log >out/rss.txt
xz -c -6 cache/probe.tsv >out/nodes.tsv.xz
