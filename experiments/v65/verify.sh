#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 basis.py | diff -u out/summary.txt -
