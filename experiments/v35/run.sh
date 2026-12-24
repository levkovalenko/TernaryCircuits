#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
pair(){
    local label=$1 first=$2 second=$3
    TC17="$first" taskset -c "${CPU:-2}" cache/bench "$model" cache/"$label" 2 "$first" "$second" \
      "$first" "$second" "$second" "$first" "$first" "$second" >out/"$label".csv 2>cache/"$label".log
    python3 report.py "$label" --collect | tee out/"$label".txt
}
pair fields fast35 direct35
pair radix split33 radix34
