#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
g++ -std=c++17 -O3 -march=native -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" test.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" \
    -lggml-base -lggml-cpu -o cache/check
cache/check
