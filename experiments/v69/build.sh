#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache out
python3 configure.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
bash ../v41/local.sh "$p" ../v57/cache/test.cpp cache/test
cache/test
