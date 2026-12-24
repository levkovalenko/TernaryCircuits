#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CPU=${CPU:-$(python -c 'import os;print(min(os.sched_getaffinity(0)))')}
for feature in avx512_bf16 avx512_vnni avx512bw; do
  grep -qw "$feature" /proc/cpuinfo || { echo "Missing $feature"; exit 1; }
done
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fPIC -shared dense.cpp -o dense.so
taskset -c "$CPU" python -u dense_run.py | tee dense.log
