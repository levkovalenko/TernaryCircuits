#!/usr/bin/env bash
# Five continuations from a shared prefill. --direct selects the original loading mode.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
unset LD_LIBRARY_PATH TC_TRACE
export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive TC_LABEL=warm
awk '$3=="legacy" {$1=0;print}' plan.txt >cache/repeat.plan
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
tag=repeat
modes=(leader pair)
options=()
if [[ ${3:-} == --direct ]]; then
    tag=single
    modes=(pair leader)
    options=(--direct)
fi
python3 repeat.py "${options[@]}" >cache/repeat.cpp
g++ -I. -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/repeat.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -ldl -o cache/repeat
sed 's@cache/bench@cache/repeat@' ../scheduler/measure.py >cache/repeat_measure.py
for m in "${modes[@]}"; do
    name=${tag}_$m
    lib="$p/build/bin"
    if [[ $m == pair ]]; then lib="$PWD/cache/lib"; fi
    export TC_STORAGE="$m" LD_LIBRARY_PATH="$lib:$p/build/bin"
    ldd cache/repeat >"cache/$name.ldd"
    grep -Fq "$lib/libggml-cpu.so" "cache/$name.ldd"
    python3 cache/repeat_measure.py 2 "$model" "cache/$name" 1 >"out/$name.csv" 2>"cache/$name.log"
    grep -E '^(MEM|RESET|LOAD|INIT|PAGES|STEP|BANK|FREE|START|DONE),' "cache/$name.log" >"out/$name.log"
    grep -E '^(LOAD|START|DONE),' "cache/$name.log"
done
