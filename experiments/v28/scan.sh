#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
python3 manifest.py "$model" >cache/manifest
g++ -std=c++17 -O3 -march=native scan.cpp -o cache/scan
cache/scan "$model" cache/sets <cache/manifest >out/census.csv
