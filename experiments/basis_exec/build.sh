#!/usr/bin/env bash
# Pinned stock Prism provides the actual Q8_0 converter.
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache
python3 ../v42/generate.py >cache/kernel42.hpp
python3 ../v46/fuse.py >cache/fused.hpp
sed -n '/^static inline void finish22(/,/^}/p' ../v22/kernels.hpp >cache/finish.hpp
g++ -std=c++17 -march=native -O3 -Wall -Wextra -Wno-maybe-uninitialized -Wno-uninitialized \
    -I"$p/ggml/include" -I"$p/ggml/src" bench.cpp -L"$p/build/bin" \
    -Wl,-rpath,"$p/build/bin" -lggml-cpu -lggml-base -o cache/bench
