#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export CPU=${CPU:-$(python -c 'import os;print(min(os.sched_getaffinity(0)))')}
if ! grep -qw avx512_vnni /proc/cpuinfo || ! grep -qw avx512bw /proc/cpuinfo; then
  echo "This benchmark needs AVX-512 BW and VNNI." >&2
  exit 1
fi
if [[ ! -e gate.bin ]]; then
  python verify.py --restore
else
  python verify.py
fi
g++ -O3 -std=c++17 -fPIC -shared pairs.cpp -o pairs.so
python -m unittest -v
python joint.py
python export.py
python emit.py > v2/asm.txt
python vectorize.py
gcc -c gate0.s -o gate0.o
gcc -c gate32.s -o gate32.o
size gate0.o >> v2/asm.txt
size gate32.o >> v2/asm.txt
flags=(-O3 -march=native -ffp-contract=off -std=c++17)
g++ "${flags[@]}" hot.cpp gate0.o -o hot
g++ "${flags[@]}" batch.cpp gate32.o -o batch
taskset -c "$CPU" ./hot > v2/hot.csv
taskset -c "$CPU" ./batch > v2/batch.csv
bash run.sh 51 > v2/bench.csv
python compile_all.py > v2/compile.log
bash full.sh
python summary.py | tee v2/summary.txt
