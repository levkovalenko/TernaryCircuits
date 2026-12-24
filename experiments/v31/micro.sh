#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out cache
python3 emit.py 28 29 30 31 >cache/all.hpp
for name in test micro; do
    g++ -std=c++17 -O3 -march=native -Icache "$name.cpp" -o "cache/$name"
done
cache/test
taskset -c "${MICRO_CPU:-4}" cache/micro >out/micro.csv
