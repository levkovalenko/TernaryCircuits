#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v28/manifest.py "$model" >cache/manifest
bash ../v41/local.sh "$p" pair.cpp cache/pair
cache/pair "$model" <cache/manifest >cache/groups.csv
