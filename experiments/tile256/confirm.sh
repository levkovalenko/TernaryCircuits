#!/usr/bin/env bash
# Independent weight panels. Same binary, synthetic activations and permutation order as stripe.sh.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
awk '/^blk\.(14|15)\./' cache/manifest >cache/confirm
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/stripe "$model" <cache/confirm >out/confirm.csv 2>cache/confirm.log
