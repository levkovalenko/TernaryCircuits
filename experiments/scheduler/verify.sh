#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 test_scopes.py
python3 audit.py
python3 report.py | cmp - RESULTS.md
