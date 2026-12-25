#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v58/bench.py >cache/bench.cpp
sed -i '/std::ifstream in/s@out/continuation.ids@../v58/out/continuation.ids@' cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
unset LD_LIBRARY_PATH TC_TRACE
for name in ${VERSIONS:-v46 lut8 lut7}; do
    case "$name" in
        v46) id=5;;
        lut7) id=4;;
        lut8) id=6;;
        *) exit 2;;
    esac
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/all.plan
    date -u
    TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=b32F TC_LABEL="$name" taskset -c "${CPU:-2}" cache/bench "$model" cache/"$name" 5 >out/"$name".csv 2>cache/"$name".log
    cmp cache/"$name".ids ../v58/out/prompt.ids
    echo "$name done"
done
