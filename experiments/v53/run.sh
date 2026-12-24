#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out cache
python3 sample.py "${1:-../v17/cache/model.gguf}"
python3 groups.py | tee out/summary.txt
