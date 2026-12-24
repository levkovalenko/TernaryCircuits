#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p out
g++ -std=c++17 -O3 -march=native -fopenmp-simd -Wall -Wextra -Werror -fPIC -shared distances.cpp -o distances.so
python3 -m unittest -v
if [[ "${TEST_ONLY:-0}" != 1 ]]; then
    (cd ../v4 && sha256sum -c weights.sha256)
    (cd ../v6 && sha256sum -c testdata.sha256)
    python3 geometry.py --jobs "${JOBS:-4}"
    python3 verify.py | tee out/verify.txt
fi
python3 plans.py | tee out/summary.txt
