#!/usr/bin/env bash
# Run only one model at a time. Never modify the reference or stock backend.
set -euo pipefail
cd "$(dirname "$0")"
leader=../v17/cache/leader
model=../v17/cache/model.gguf
stock=../v58/cache/prism
mkdir -p cache out
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
export OPENBLAS_NUM_THREADS=1
python3 build.py "$leader"
bash bounds.sh "$leader" >out/bounds.log
for mode in leader dict owned pair hybrid cache; do
    bash run.sh "$leader" "$model" "$mode" "$mode"
done
bash stock.sh "$stock" "$model"
bash repeat.sh "$leader" "$model"
python3 audit.py --collect
python3 report.py >RESULTS.md
bash verify.sh
