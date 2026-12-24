#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
for mode in circuit pq vnni stock; do
    if [[ $mode == circuit ]]; then
        rm -f cache/circuit.ids
    else
        cp cache/circuit.tokens cache/"$mode".ids
    fi
    TC17=$mode taskset -c "${CPU:-2}" ./bench "$model" "cache/$mode" 3 6 1 >"out/$mode.csv" 2>"cache/$mode.log"
    tail -1 "out/$mode.csv"
done
for i in {0..6}; do cmp "cache/circuit-$i.bin" "cache/vnni-$i.bin"; done
bash control.sh "$model"
bash paired.sh "$model"
export OPENBLAS_NUM_THREADS=1
python3 graphs.py --extract
python3 compare.py
python3 report.py | tee out/summary.txt
python3 partition.py | tee out/partition.txt
python3 paired.py --extract | tee out/paired.txt
