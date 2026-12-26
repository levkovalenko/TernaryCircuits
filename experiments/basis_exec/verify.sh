#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 plans.py
python3 certificate.py
if [[ $# -eq 1 ]]; then
    bash build.sh "$1"
    cache/bench check
    python3 certificate.py --executable
fi
python3 report.py | cmp - RESULTS.md
