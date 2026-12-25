#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
bash ../v83/verify.sh
python3 audit.py
python3 compare.py | diff -u RESULTS.md -
