#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache out
python3 configure.py "$p"
python3 test.py >cache/test.cpp
bash ../v41/local.sh "$p" cache/test.cpp cache/test
cache/test
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
