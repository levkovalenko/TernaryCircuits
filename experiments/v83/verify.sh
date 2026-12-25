#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 calibrate.py | diff -u out/policy.txt -
