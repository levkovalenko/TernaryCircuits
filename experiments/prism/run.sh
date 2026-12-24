#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
v3=$(realpath ../v3)
v4=$(realpath ../v4)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++20 -O3 -march=native -ffp-contract=off -I"$v3" -I"$v4/include" prism_test.cpp \
    -L"$v4/lib" -L"$v3" -Wl,-rpath,"$v4/lib:$v3" -l:libggml-cpu.so.0 \
    -l:libggml-base.so.0 -lbonsai_gate_up -o "$tmp/prism_test"
cd "$v3"
taskset -c "${CPU:-$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')}" "$tmp/prism_test"
