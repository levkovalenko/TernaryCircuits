#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
python3 ../v28/manifest.py ../v17/cache/model.gguf >cache/manifest
g++ -std=c++17 -O3 -march=native -shared -fPIC ../v76/dense.cpp -o cache/dense.so
python3 experiment.py
