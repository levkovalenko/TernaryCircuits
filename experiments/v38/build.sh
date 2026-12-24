#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
if [[ $# == 0 ]]; then
    bash ../v17/build.sh
    p=$(ls -dt ../v17/cache/build-* | head -1)
else
    p=$1
fi
p=$(realpath "$p")
python3 install.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
python3 ../v35/bench.py | sed s/direct35/joint38/g >cache/bench.cpp
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" cache/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
bash ../v25/test.sh "$p"
