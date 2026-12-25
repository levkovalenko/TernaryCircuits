#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../v71/policy.py | diff -u out/policy.txt -
python3 ../v71/policy.py --header | diff -u out/pick.hpp -
python3 ../v71/report.py | diff -u out/summary.txt -
python3 ../v71/breakdown.py | diff -u out/breakdown.csv -
python3 ../v71/replay.py | diff -u out/replay.txt -
