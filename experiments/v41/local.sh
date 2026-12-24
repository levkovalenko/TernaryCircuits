#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
src=$2
dest=$3
g++ -std=c++17 -O3 -march=native -Icache -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" "$src" -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" \
    -lggml-base -lggml-cpu -o "$dest"
