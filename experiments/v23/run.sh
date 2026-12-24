#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
bash series.sh "$model" | tee cache/series.log
python3 collect.py
python3 report.py | tee out/summary.txt
python3 extremes.py | tee out/extremes.txt
python3 diagnostics.py | tee out/diagnostics.txt
