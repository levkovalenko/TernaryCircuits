#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for f in ../v46/*.sh ./*.sh; do bash -n "$f"; done
python3 ../v46/micro.py | diff -u ../v46/out/micro.txt -
python3 ../v46/micro.py --extra | diff -u ../v46/out/extra.txt -
python3 ../v46/micro.py --decode | diff -u out/micro.txt -
python3 report.py | diff -u out/summary.txt -
python3 bandwidth.py | diff -u out/bandwidth.txt -
python3 combined.py | diff -u out/combined.txt -
