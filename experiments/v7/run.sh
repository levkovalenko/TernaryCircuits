#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
g++ -std=c++20 -O3 -shared -fPIC reuse.cpp -o sharing.so
g++ -std=c++20 -O3 -shared -fPIC ../v6/search.cpp -o ../v6/search.so
python3 -m unittest -v
python3 depth_pilot.py
python3 experiment.py --jobs "$jobs"
python3 pack.py
python3 early.py --jobs "$jobs"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 experiment.py --jobs "$jobs" --holdout
    python3 early.py --jobs "$jobs" --holdout
fi
python3 summary.py | tee out/summary.txt
