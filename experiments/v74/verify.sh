#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 report.py | diff -u out/summary.txt -
python3 speed.py | diff -u out/speed.txt -
