#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p out
python3 schedule.py | tee out/summary.txt
(cd ../v4 && sha256sum -c weights.sha256)
(cd ../v6 && sha256sum -c testdata.sha256)
python3 check.py | tee out/verify.txt
