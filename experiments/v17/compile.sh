#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=$(realpath "$1")
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o bench
