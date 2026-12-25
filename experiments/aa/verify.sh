#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 test_stats.py
python3 audit.py
python3 report.py | diff -u RESULTS.md -
