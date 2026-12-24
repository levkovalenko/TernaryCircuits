#!/usr/bin/env bash
# Resolve remaining mapped GGUF tensors at load time. Same CPU_REPACK routes.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
sed 's/LLAMA_LOAD_MODE_MMAP/LLAMA_LOAD_MODE_NONE/' ../v23/bench.cpp >cache/resident.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/resident.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/resident
for m in plain42 plain25; do
    id=1
    if [[ $m == plain42 ]];then id=5;fi
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/"$m".plan
    TC17=auto40 TC40_PLAN="cache/$m.plan" taskset -c "${CPU:-2}" cache/resident "$model" cache/"$m" 3 >out/"$m".csv 2>cache/"$m".log
    python3 report.py "$m" --collect
done
python3 report.py --plain |tee out/resident.txt
