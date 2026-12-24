#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
mkdir -p out
g++ -std=c++20 -Wall -Wextra -Werror -O3 -march=native -shared -fPIC tree.cpp -o grow.so
python3 -m unittest -v
python3 exact.py
python3 experiment.py --jobs "$jobs"
python3 catalog.py --jobs "$jobs"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 experiment.py --jobs "$jobs" --holdout
    python3 catalog.py --jobs "$jobs" --holdout
fi
python3 hybrid.py | tee out/hybrid.txt
python3 replay.py | tee out/replay.txt
python3 summary.py | tee out/summary.txt
