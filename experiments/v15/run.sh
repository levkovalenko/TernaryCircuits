#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
mkdir -p out cache
g++ -std=c++20 -Wall -Wextra -Werror -O3 -march=native -fPIC -shared factor.cpp -o extend.so
g++ -std=c++20 -O3 -fPIC -shared ../v8/search.cpp -o ../v8/search.so
g++ -std=c++20 -O3 -fPIC -shared ../v10/residual.cpp -o ../v10/residual.so
python3 -m unittest -v
measure_blocks() {
    if [[ "${USE_CACHE:-0}" != 1 ]]; then
        python3 ../v11/reconstruct.py --jobs "$jobs" "$@"
    fi
    python3 inputs.py --jobs "$jobs" "$@"
    python3 first.py --jobs "$jobs" "$@"
    python3 second.py --jobs "$jobs" "$@"
    python3 export.py --jobs "$jobs" "$@"
    python3 footprint.py "$@"
}
measure_blocks
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    measure_blocks --holdout
fi
python3 replay.py | tee out/replay.txt
python3 audit_tables.py | tee out/summary.txt
python3 tradeoff.py | tee out/tradeoff.txt
