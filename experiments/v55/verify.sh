#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../v53/circuit.py | diff -u out/summary.txt -
