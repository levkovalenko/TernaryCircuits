#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=$(realpath ../v17/cache/leader)
model=$(realpath ../v17/cache/model.gguf)
mkdir -p cache out
awk '{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
python3 ../v28/manifest.py "$model" >cache/manifest
export TC17=auto40 TC40_PLAN=cache/all.plan TC_KERNEL=adaptive LD_LIBRARY_PATH="$p/build/bin"
taskset -c 2 python3 - "$model" >out/probe.log 2>cache/probe.log <<'PY'
from ctypes import CDLL,c_char_p
import sys
probe=CDLL("cache/bounds/libggml-cpu.so.0").tc_probe16
probe.argtypes=[c_char_p]
probe.restype=None
probe(sys.argv[1].encode())
PY
