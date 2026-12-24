#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
g++ -std=c++20 -O3 -fPIC -shared ../v8/search.cpp -o ../v8/search.so
g++ -std=c++20 -O3 -fPIC -shared ../v10/residual.cpp -o ../v10/residual.so
g++ -std=c++20 -O3 -fPIC -shared gaps.cpp -o gaps.so
python3 -m unittest -v
python3 reconstruct.py --jobs "$jobs"
python3 bench.py --jobs "$jobs"
python3 replay.py | tee out/replay.txt
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    python3 reconstruct.py --jobs "$jobs" --holdout
    python3 bench.py --jobs "$jobs" --holdout
fi
python3 summary.py | tee out/summary.txt
