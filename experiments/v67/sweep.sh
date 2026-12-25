#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
python3 ../v66/export.py
python3 ../v46/fuse.py >cache/fused.hpp
python3 generate.py >cache/schedule.hpp
cp ../v66/tensor.hpp cache/
sed 's/"tensor.hpp"/"schedule.hpp"/' ../v66/common.hpp >cache/common.hpp
python3 make.py >cache/sweep.cpp
CPLUS_INCLUDE_PATH="$PWD" bash ../v41/local.sh "$p" cache/sweep.cpp cache/sweep
taskset -c "${CPU:-2}" cache/sweep >out/runs.csv "$model" <cache/selected
