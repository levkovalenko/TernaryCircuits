#!/bin/bash
set -eu
cd "$(dirname "$0")"
CPU=${CPU:-$(python -c 'import os;print(min(os.sched_getaffinity(0)))')}
g++ -O3 -march=native -ffp-contract=off -std=c++20 abi_bench.cpp -L. -lbonsai_gate_up -Wl,-rpath,'$ORIGIN' -o abi_bench
taskset -c "$CPU" ./abi_bench > results/library.csv 2> results/first.txt
python stats.py results/library.csv | tee results/library-summary.txt
