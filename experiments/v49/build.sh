#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 configure.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
bash test.sh "$p"
