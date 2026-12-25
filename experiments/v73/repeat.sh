#!/usr/bin/env bash
# Use the same binary and the same six permutations in a new process.
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache/replica
unset LD_LIBRARY_PATH TC_TRACE
TC17=auto40 TC40_PLAN=cache/all.plan TC_LABEL=paired TC_KERNEL=b32F taskset -c "${CPU:-2}" cache/bench "$model" cache/replica/pair 6 >out/second_runs.csv 2>cache/replica/bench.log
cmp cache/replica/pair.ids ../v58/out/prompt.ids
