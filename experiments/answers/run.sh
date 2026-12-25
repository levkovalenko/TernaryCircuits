#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
cd "$(dirname "$0")"
unset TC17 TC40_PLAN TC_KERNEL TC_EPOCH LD_LIBRARY_PATH
case "$name" in
    stock) test ! -f "$p/ggml/src/ggml-cpu/tc17.hpp"; repeats=1; backend="$p/build/bin";;
    test|legacy) repeats=2; backend="$PWD/cache/backend"
        export LD_LIBRARY_PATH="$backend:$p/build/bin" TC17=auto40 TC40_PLAN=cache/all.plan
        awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan;;
    *) exit 2;;
esac
d="cache/$name"
mkdir -p "$d" out
sha256sum -c frozen.sha256
python3 make_bench.py >"$d/main.cpp"
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" "$d/main.cpp" -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o "$d/bench"
ldd "$d/bench" >"$d/libs"
grep -Fq "$p/build/bin/libllama.so" "$d/libs"
grep -Fq "$backend/libggml-cpu.so" "$d/libs"
TC_LABEL="$name" taskset -c "${CPU:-2}" "$d/bench" "$model" "$d" "$repeats" >"out/$name.csv" 2>"$d/log"
grep -E '^(START|STEP|PEAK),|^[0-9a-f]{64}  cache/' "$d/log" >"out/$name.txt"
