#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 algebra.py | diff -u out/algebra.txt -
python3 report.py | diff -u out/summary.txt -
python3 report.py --second | diff -u out/second_summary.txt -
python3 pooled.py | diff -u out/pooled.txt -
