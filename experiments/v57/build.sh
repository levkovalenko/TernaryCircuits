#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 configure.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
bash ../v41/local.sh "$p" cache/test.cpp cache/test
cache/test | tee out/tests.txt
