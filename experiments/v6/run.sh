#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
mkdir -p out
g++ -std=c++20 -O3 -shared -fPIC search.cpp -o search.so
python3 discover.py "$jobs"
python3 direct.py "$jobs"
python3 synth.py "$jobs"
python3 pluscheck.py "$jobs"
python3 distance.py
python3 -m unittest -v
python3 demo.py | tee out/demo.txt
if [ "${HOLDOUT:-0}" = "1" ]; then
    python3 fetch.py
    python3 holdout.py "$jobs"
fi
python3 summary.py
