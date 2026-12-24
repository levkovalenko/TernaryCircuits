#!/bin/bash
set -eu
cd "$(dirname "$0")"
CXX=${CXX:-g++}
flags=(-std=c++20 -O3 -march=native -ffp-contract=off -Iinclude)
link=(-Llib '-Wl,-rpath,$ORIGIN/lib' -l:libggml-cpu.so.0 -l:libggml-base.so.0)
"$CXX" "${flags[@]}" layer.cpp "${link[@]}" -o layer
"$CXX" "${flags[@]}" screen.cpp -o screen
"$CXX" "${flags[@]}" fp.cpp "${link[@]}" -o fp
"$CXX" "${flags[@]}" ablate.cpp "${link[@]}" -o ablate
