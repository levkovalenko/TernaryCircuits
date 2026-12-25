#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache
bash ../v41/local.sh "$p" lengths.cpp cache/lengths
for i in {1..8}; do echo '544 3 5'; done >cache/synthetic.plan
TC17=auto40 TC40_PLAN=cache/synthetic.plan cache/lengths
