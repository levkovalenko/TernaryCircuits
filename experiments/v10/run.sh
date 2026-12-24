#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
mkdir -p out
g++ -std=c++20 -O3 -fPIC -shared ../v8/search.cpp -o ../v8/search.so
g++ -std=c++20 -O3 -fPIC -shared residual.cpp -o residual.so
g++ -std=c++20 -O3 -fPIC -shared wide.cpp -o wide.so
python3 -m unittest -v
python3 search_dictionary.py --jobs "$jobs"
python3 probe_wide.py --jobs "$jobs"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 search_dictionary.py --jobs "$jobs" --holdout
fi
python3 export.py | tee out/example.txt
python3 summary.py | tee out/summary.txt
