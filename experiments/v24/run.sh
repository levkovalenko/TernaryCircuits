#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache out
bash series.sh "$model" | tee cache/series.log
python3 analyze.py --collect
