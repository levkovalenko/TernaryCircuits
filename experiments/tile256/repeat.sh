#!/usr/bin/env bash
# Same executable and schedule on late layers, with the same seed and reverse matrix order.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
awk '!/^blk\.63\.ffn_/' cache/manifest | tac >cache/late
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/sweep "$model" <cache/late >out/late.csv 2>cache/late.log
