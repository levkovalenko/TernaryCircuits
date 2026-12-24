#!/usr/bin/env bash
# Reverse the two fast implementations on the same tokens, in separate loads.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
for mode in vnni pq; do
    cp cache/circuit.tokens cache/"reverse-$mode".ids
    TC17=$mode taskset -c "${CPU:-2}" ./bench "$model" "cache/reverse-$mode" 3 6 1 \
        > "out/reverse-$mode.csv" 2> "cache/reverse-$mode.log"
    for i in {0..6}; do
        cmp "cache/$mode-$i.bin" "cache/reverse-$mode-$i.bin"
    done
    tail -1 "out/reverse-$mode.csv"
done
