#!/usr/bin/env bash
# Full pipeline, using a local copy of the exact v17 GGUF.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
bash ../v28/scan.sh "$model"
python3 ../v28/census.py | tee ../v28/out/coverage.txt
for v in 28 29 30; do python3 ../v$v/synth.py; done
python3 compressors.py
python3 synth.py
python3 certificate.py | tee out/certificate.txt
g++ -std=c++17 -O3 -march=native cones.cpp -o cache/cones
cache/cones >out/cones.csv
bash micro.sh
python3 compare.py | tee out/comparison.txt
bash build.sh
bash run.sh "$model"
