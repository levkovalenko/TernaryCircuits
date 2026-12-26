#!/usr/bin/env bash
# One process per build. Run serially, never share the cache between processes.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
name=$3
cd "$(dirname "$0")"
mkdir -p out cache
unset TC17 TC40_PLAN TC_KERNEL TC_TRACE LD_LIBRARY_PATH
case "$name" in
    stock|stock_trace)
        test ! -f "$p/ggml/src/ggml-cpu/tc17.hpp"
        echo '0 cal legacy 1000 0 stock 1' >out/plan.txt;;
    leader|leader_trace)
        cmp ../v71/out/pick.hpp "$p/ggml/src/ggml-cpu/pick.hpp"
        export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive
        awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
        echo "0 cal legacy 1000 0 leader 1" >out/plan.txt;;
    *) exit 2;;
esac
cp out/plan.txt "out/$name.plan"
python3 ../aa/bench.py >cache/bench.cpp
if [[ $name == *_trace ]]; then
    python3 scopes.py "$p" "$name"
    export LD_LIBRARY_PATH="$PWD/cache/$name:$p/build/bin"
fi
flags=()
if [[ $name == *_trace ]]; then flags=(-I. -rdynamic); fi
g++ "${flags[@]}" -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
ldd cache/bench >"cache/$name.ldd"
grep -Fq "$p/build/bin/libllama.so" "cache/$name.ldd"
backend="$p/build/bin"
if [[ $name == *_trace ]]; then backend="$PWD/cache/$name"; fi
grep -Fq "$backend/libggml-cpu.so" "cache/$name.ldd"
grep -Fq "$backend/libggml-base.so" "cache/$name.ldd"
if [[ ${BUILD_ONLY:-0} == 1 ]]; then exit 0; fi
TC_LABEL=warm python3 measure.py "${CPU:-2}" "$model" "cache/$name" "$(wc -l <out/plan.txt)" \
    >"out/$name.csv" 2>"cache/$name.log"
grep -E '^(LOAD|START|DONE),' "cache/$name.log"
if [[ $name == *_trace ]]; then
    cp "cache/$name.scopes" "out/$name.scopes"
    xz -6c "cache/$name.tsv" >"out/$name.tsv.xz"
fi
