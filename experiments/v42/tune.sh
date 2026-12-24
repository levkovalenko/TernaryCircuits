#!/usr/bin/env bash
# Run after all V41 and V44 trials. Replaces the optional V39 block switch in this scratch tree.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 configure.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
python3 ../v41/tune.py >cache/tune.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/tune.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/tune
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/tune.plan
TC17=auto40 TC40_PLAN=cache/tune.plan taskset -c "${CPU:-2}" cache/tune "$model" cache/tune 3 >out/tune.csv 2>cache/tune.log
python3 ../v41/tuned.py --seven --collect | tee out/tune.txt
