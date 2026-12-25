#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OPENBLAS_NUM_THREADS=1 python3 analyze.py
