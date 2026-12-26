#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
python3 build.py "$p" --test
LD_LIBRARY_PATH="$p/build/bin" TC_STORAGE=cache python3 - <<'PY'
from ctypes import CDLL
test=CDLL("cache/bounds/libggml-cpu.so.0").tc_bounds
test.restype=None
test()
PY
