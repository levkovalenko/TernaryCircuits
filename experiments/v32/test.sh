#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v31/emit.py 31 >cache/all.hpp
python3 emit.py >cache/chunks.hpp
g++ -std=c++17 -O3 -march=native -fstack-usage -Icache -I../v31 test.cpp -o cache/check
cache/check
