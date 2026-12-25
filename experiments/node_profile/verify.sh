#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 calls.py
python3 -m unittest -v test_nodes.py
python3 nodes.py
python3 report.py | diff -u RESULTS.md -
