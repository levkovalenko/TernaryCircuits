#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash ../v79/verify.sh
python3 ../v79/report.py | diff -u out/summary.txt -
python3 compare.py | diff -u RESULTS.md -
