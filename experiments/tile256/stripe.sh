#!/usr/bin/env bash
# After run.sh. A fresh comparison, separate from the two main runs.
set -euo pipefail
p=$(realpath "$1")
model=$(realpath "$2")
cd "$(dirname "$0")"
printf '#define TEST_STRIPE\n#include "../sweep.cpp"\n' >cache/stripe.cpp
bash ../v41/local.sh "$p" "$PWD/cache/stripe.cpp" cache/stripe
awk '/^blk\.(30|31)\./' cache/manifest >cache/middle
TC17=auto40 TC40_PLAN=cache/all.plan taskset -c "${CPU:-2}" cache/stripe "$model" <cache/middle >out/middle.csv 2>cache/stripe.log
