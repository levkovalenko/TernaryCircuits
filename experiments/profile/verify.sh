#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 amdahl.py | diff -u out/summary.txt -
