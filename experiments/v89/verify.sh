#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../v84/audit.py
python3 ../quality/analyze.py
python3 -m unittest -v test_interaction.py
python3 analyze.py | diff -u RESULTS.md -
