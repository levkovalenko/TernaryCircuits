#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
mode=$4
cd "$(dirname "$0")"
mkdir -p out cache
unset LD_LIBRARY_PATH TC_TRACE TC_FFN
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_LABEL=warm
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
case "$mode" in
    probe) echo '0 test sample 232 0 probe 1' >out/plan.txt;;
    stream|glu|pack|full) echo "0 cal legacy 1000 0 $mode 1" >out/plan.txt;;
    *) exit 2;;
esac
cp out/plan.txt "out/$name.plan"
if [[ ${BUILT:-0} != 1 ]]; then
    python3 build.py "$p"
    g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/flow.cpp -L"$p/build/bin" \
        -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/flowbench
fi
export LD_LIBRARY_PATH="$PWD/cache/flow:$p/build/bin"
ldd cache/flowbench >"cache/$name.ldd"
grep -Fq "$PWD/cache/flow/libggml-cpu.so" "cache/$name.ldd"
if [[ ${BUILD_ONLY:-0} == 1 ]]; then exit 0; fi
sed 's|cache/bench|cache/flowbench|' ../scheduler/measure.py >cache/measure.py
python3 cache/measure.py 2 "$model" "cache/$name" 1 >"out/$name.csv" 2>"cache/$name.log"
grep -E '^(LOAD|START|DONE),' "cache/$name.log"
grep '^FLOW,' "cache/$name.log" >"out/$name.flow"
