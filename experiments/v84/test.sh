#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache
awk 'NR==1{print 544,3,5;next}{print $1,$2,5}' ../v40/out/block.plan >cache/all.plan
bash ../v41/local.sh "$p" lengths.cpp cache/lengths
TC17=auto40 TC40_PLAN=cache/all.plan cache/lengths
