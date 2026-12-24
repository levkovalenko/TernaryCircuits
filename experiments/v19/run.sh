#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p out
python3 -m unittest -v
(cd ../v4 && sha256sum -c weights.sha256)
(cd ../v6 && sha256sum -c testdata.sha256)
python3 padding.py
python3 report.py | tee out/summary.txt
