#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v28/manifest.py "$model" >cache/manifest
g++ -std=c++17 -O3 -march=native -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" calibrate.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" \
    -lggml-base -lggml-cpu -o cache/calibrate
taskset -c "${CPU:-2}" cache/calibrate "$model" <cache/manifest >out/calibration.csv
python3 solve.py --collect | tee out/solution.txt
