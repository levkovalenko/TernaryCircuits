#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache
g++ -std=c++17 -O2 -I"$p/include" -I"$p/ggml/include" vocab.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/vocab
cache/vocab "$model" <tasks.tsv >cache/inputs.txt 2>cache/vocab.log
