#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for f in avx512f avx512bw avx512vl avx512dq avx512_vnni; do
 grep -qw "$f" /proc/cpuinfo || { echo "Missing $f" >&2; exit 1; }
done
sha256sum --quiet -c weights.sha256
