#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p out
g++ -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared credits.cpp -o credits.so
python3 -m unittest -v
if [[ "${TEST_ONLY:-0}" != 1 ]]; then
    python3 study.py --jobs "${JOBS:-3}"
    if [[ "${HOLDOUT:-0}" == 1 ]]; then
        python3 study.py --jobs "${JOBS:-3}" --holdout
    fi
fi
python3 summary.py | tee out/summary.txt
