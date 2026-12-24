#!/usr/bin/env bash
# Same library, original v23 forward loop. Compare one fixed layout per load.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" ../v23/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/repeat
for m in block25 repeat; do
    id=1
    if [[ $m == repeat ]]; then id=5;fi
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/"$m".plan
    TC17=auto40 TC40_PLAN="cache/$m.plan" taskset -c "${CPU:-2}" cache/repeat "$model" cache/"$m" 3 >out/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py |tee out/repeat.txt
