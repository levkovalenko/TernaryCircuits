#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
cp cache/circuit.tokens cache/pair.ids
TC17=pair taskset -c "${CPU:-2}" ./bench "$model" cache/pair 2 6 1 >cache/pair.csv 2>cache/pair.log
tail -1 cache/pair.csv
