#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 tune.py >cache/tune.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/tune.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/tune
TC17=hybrid39 taskset -c "${CPU:-2}" cache/tune "$model" cache/tune 3 >out/tune.csv 2>cache/tune.log
python3 tuned.py --collect | tee out/tune.txt
