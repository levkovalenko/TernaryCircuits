#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p cache out
run_mode() {
    local mode=$1 id=$2 reps=$3
    local label=$mode-$id
    echo "$(date -u +%T) start $label x$reps"
    TC17="$mode" taskset -c "${CPU:-2}" ./cache/bench "$model" "cache/$label" "$reps" \
      >"out/$label.csv" 2>"cache/$label.log" || { tail -18 "cache/$label.log"; exit 1; }
    echo "$(date -u +%T) end $label"
}
