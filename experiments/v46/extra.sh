#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
python3 fuse.py >cache/fused.hpp
python3 extra.py >cache/extra.cpp
CPLUS_INCLUDE_PATH="$PWD" bash ../v41/local.sh "$p" cache/extra.cpp cache/extra
taskset -c "${CPU:-2}" cache/extra "$model" <cache/manifest >out/extra.csv
