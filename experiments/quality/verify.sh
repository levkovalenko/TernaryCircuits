#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 analyze.py
python3 -m unittest -v test_prefix.py
