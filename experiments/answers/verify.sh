#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
sha256sum -c frozen.sha256
python3 -m unittest -v test_answers.py
python3 corpus.py | diff -u out/overlap.csv -
python3 audit.py
python3 results.py | diff -u RESULTS.md -
python3 plot.py | diff -u out/quality.svg -
