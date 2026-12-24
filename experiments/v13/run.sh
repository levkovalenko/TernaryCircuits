#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-3}
mkdir -p out
g++ -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared pack.cpp -o basis_pack.so
g++ -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared search.cpp -o basis_search.so
if [[ "${USE_CACHE:-0}" != 1 ]]; then
    g++ -std=c++20 -O3 -fPIC -shared ../v8/search.cpp -o ../v8/search.so
    g++ -std=c++20 -O3 -fPIC -shared ../v10/residual.cpp -o ../v10/residual.so
    python3 ../v11/reconstruct.py --jobs "$jobs"
fi
python3 small.py
python3 local.py --jobs "$jobs"
python3 pack.py --jobs "$jobs"
if [[ "${HOLDOUT:-0}" == 1 ]]; then
    (cd ../v6 && python3 fetch.py)
    if [[ "${USE_CACHE:-0}" != 1 ]]; then
        python3 ../v11/reconstruct.py --jobs "$jobs" --holdout
    fi
    python3 local.py --jobs "$jobs" --holdout
    python3 pack.py --jobs "$jobs" --holdout
fi
python3 -m unittest -v
python3 replay.py | tee out/replay.txt
python3 summary.py | tee out/summary.txt
