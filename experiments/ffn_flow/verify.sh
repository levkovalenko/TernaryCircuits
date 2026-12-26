#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 account.py
python3 values.py
python3 audit.py
python3 test_flow.py
python3 report.py | cmp - RESULTS.md
