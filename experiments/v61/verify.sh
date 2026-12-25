#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../v59/report.py . | diff -u out/summary.txt -
