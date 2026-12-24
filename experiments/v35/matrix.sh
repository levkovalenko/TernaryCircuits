#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
echo "bebb8f2fbc155f5d84afa3d5167b5a575d7fb4853d390556a4eb9f576096fc42  ../v4/gate.bin" | sha256sum -c -
python3 control.py >cache/control.hpp
g++ -std=c++17 -O3 -march=native -Icache -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" matrix.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" \
    -lggml-base -lggml-cpu -o cache/matrix
taskset -c "${CPU:-2}" cache/matrix ../v4/gate.bin >out/matrix.csv
python3 summary.py | tee out/matrix.txt
taskset -c "${CPU:-2}" cache/matrix ../v4/gate.bin long >out/long.csv
python3 summary.py long | tee out/long.txt
