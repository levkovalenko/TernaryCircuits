#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 ../v46/fuse.py >cache/fused.hpp
python3 generate.py >cache/all49.hpp
CPLUS_INCLUDE_PATH="$PWD" bash ../v41/local.sh "$p" test.cpp cache/test
cache/test
