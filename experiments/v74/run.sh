#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=../v17/cache/model.gguf
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
g++ -std=c++17 -O3 -march=native -fopenmp scan.cpp -o cache/roundtrip
OMP_NUM_THREADS="${JOBS:-4}" cache/roundtrip "$model" <cache/manifest >cache/roundtrip.csv
mv cache/roundtrip.csv out/counts.csv
