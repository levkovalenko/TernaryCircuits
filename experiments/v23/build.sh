#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
if [[ $# -eq 0 ]]; then
    bash ../v22/build.sh
    p=$(ls -dt ../v17/cache/build-* | head -1)
else
    p=$1
fi
p=$(realpath "$p")
g++ -std=c++17 -Wall -Wextra -Wno-maybe-uninitialized -O3 -march=native -I"$p/include" -I"$p/ggml/include" bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench.new
mv cache/bench.new cache/bench
