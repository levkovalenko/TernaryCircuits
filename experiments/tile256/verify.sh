#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m unittest -v test_sweep.py
python3 analyze.py
python3 report.py | diff -u RESULTS.md -
python3 stripe.py | diff -u out/stripe.txt -
