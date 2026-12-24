#!/usr/bin/env bash
# Run only after the standalone modes. Recompile a distinct pair implementation.
set -euo pipefail
model=$(realpath "$1")
p=$(realpath "$2")
cd "$(dirname "$0")"
python3 install.py "$p"
python3 install_pair.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
cp cache/vnni.tokens cache/bitpair.ids
TC17=pair taskset -c "${CPU:-2}" ./cache/bench "$model" cache/bitpair 2 6 1 >cache/bitpair.csv 2>cache/bitpair.log
for i in {0..6}; do cmp "cache/bitpair-$i.bin" "cache/vnni-$i.bin"; done
python3 paired.py --extract
python3 paired.py | tee out/paired.txt
