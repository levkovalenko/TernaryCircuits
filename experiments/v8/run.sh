#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
g++ -std=c++20 -O3 -fPIC -shared search.cpp -o search.so
check=$(mktemp -d)
trap 'rm -rf "$check"' EXIT
g++ -std=c++20 -O2 test_packing.cpp -o "$check/test"
"$check/test"
python3 -m unittest -v
python3 experiment.py --jobs "$jobs"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 experiment.py --jobs "$jobs" --holdout
fi
python3 summary.py | tee out/summary.txt
