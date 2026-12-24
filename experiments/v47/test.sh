#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache
python3 ../v46/fuse.py >cache/fused.hpp
bash ../v41/local.sh "$p" test.cpp cache/test
cache/test
