#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v28/manifest.py "$model" >cache/manifest
python3 count.py >cache/count.cpp
g++ -std=c++17 -O3 -march=native cache/count.cpp -o cache/count
cache/count "$model" cache/freq <cache/manifest >cache/order
python3 report.py --collect | tee out/summary.txt
