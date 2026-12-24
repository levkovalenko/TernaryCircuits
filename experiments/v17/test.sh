#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=$(realpath "$1")
mkdir -p cache
g++ -std=c++17 -O3 -march=native -I"$p/ggml/include" -I"$p/ggml/src" test.cpp \
    -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lggml-base -lggml-cpu -o cache/check
cache/check
