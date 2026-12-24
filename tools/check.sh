#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tools/restore.py
cd experiments
for d in v1 v2; do
  (cd "$d"
   g++ -O3 -std=c++17 -fPIC -shared pairs.cpp -o pairs.so
   python3 -m unittest -v)
done
(cd v1 && python3 verify.py)
(cd v5 && python3 -m unittest -v)
(cd v6
 g++ -std=c++20 -O3 -shared -fPIC search.cpp -o search.so
 python3 -m unittest -v
 python3 summary.py | diff -u out/summary.txt -)
(cd v4 && python3 summary.py out | diff -u out/summary.txt -)
if [[ "${NATIVE:-0}" == 1 ]]; then
  (cd v4 && bash check.sh)
  (cd v3 && python3 -m unittest -v)
else
  echo "Set NATIVE=1 on a compatible Linux x86-64 AVX-512 host for v3 library tests."
fi
