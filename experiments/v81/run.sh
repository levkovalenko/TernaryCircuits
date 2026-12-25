#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
shift 3
cd "$(dirname "$0")"
mkdir -p out cache
python3 bench.py >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/"$name"
unset TC17 TC40_PLAN TC_KERNEL TC_TRACE LD_LIBRARY_PATH
case "$name" in
    stock|original) test ! -f "$p/ggml/src/ggml-cpu/tc17.hpp";;
    mixed|long)
        export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive
        awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan;;
    *) exit 2;;
esac
ldd cache/"$name" >cache/"$name".ldd
grep -Fq "$p/build/bin/libllama.so" cache/"$name".ldd
TC_LABEL="$name" taskset -c "${CPU:-2}" cache/"$name" "$model" cache/"$name" "$@" >out/"$name".csv 2>cache/"$name".log
