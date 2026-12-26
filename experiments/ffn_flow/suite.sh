#!/usr/bin/env bash
# Use a fresh checkout. Running this overwrites experimental outputs.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
mkdir -p cache out
export OPENBLAS_NUM_THREADS=1
python3 ../v17/fetch.py "$model"
BUILD_ONLY=1 bash run.sh "$p" "$model" probe probe
bash control.sh "$p" "$model" ref1
BUILT=1 bash run.sh "$p" "$model" probe probe
python3 values.py --collect "$model"
python3 audit.py --unit-only --collect
for name in pack1 pack2; do
    BUILT=1 bash run.sh "$p" "$model" "$name" pack
    for pos in {0..23}; do
        cmp "cache/$name-0-$pos.bin" "cache/ref1-0-$pos.bin"
    done
done
bash control.sh "$p" "$model" ref2
python3 account.py --collect
python3 audit.py --collect
python3 report.py >RESULTS.md
bash verify.sh
