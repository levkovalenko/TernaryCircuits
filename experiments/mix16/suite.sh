#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out cache
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  ../v17/cache/model.gguf" | sha256sum -c -
python3 build.py ../v17/cache/leader
python3 build.py ../v17/cache/leader --test
bash run.sh stock
python3 check.py stock
bash probe.sh
bash series.sh
bash run.sh stockend
python3 check.py stockend
python3 audit.py --collect
python3 report.py >RESULTS.md
bash verify.sh
