#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 compare_config.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
python3 replay.py > cache/replay.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/replay.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/replay
for v in ${VERSIONS:-39 49 42}; do
    case "$v" in
      39) id=4;;
      49) id=5;;
      42) id=6;;
      *) exit 2;;
    esac
    awk -v id="$id" '{print $1,$2,id}' ../v40/out/block.plan >cache/v"$v".plan
    TC17=auto40 TC40_PLAN=cache/v"$v".plan taskset -c "${CPU:-2}" cache/replay "$model" cache/v"$v" 4 >out/v"$v".csv 2>cache/v"$v".log
done
python3 compare.py --collect |tee out/replay.txt
