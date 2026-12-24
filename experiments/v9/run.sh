#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
g++ -std=c++20 -O3 -fPIC -shared minors.cpp -lgmpxx -lgmp -o minors.so
python3 -m unittest -v
python3 certificate.py --jobs "$jobs"
flags=()
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 certificate.py --jobs "$jobs" --holdout
    flags+=(--holdout)
fi
python3 check.py --sample "${flags[@]}"
