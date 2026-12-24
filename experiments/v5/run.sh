#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
jobs=${JOBS:-2}
python3 solve.py "$jobs"
python3 circuit.py "$jobs"
python3 depth.py
python3 down.py "$jobs"
python3 scale.py
python3 -m unittest -v
python3 demo.py | tee results/demo.txt
python3 summary.py | tee results/summary.txt
