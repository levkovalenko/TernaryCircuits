#!/usr/bin/env bash
# One process per cell. Recheck all outputs before starting the next cell.
set -euo pipefail
cd "$(dirname "$0")"
printf 'label\n' >out/order.csv
one(){
    local label=$1
    date -u
    echo "$label"
    bash run.sh "$label"
    python3 check.py "$label"
    echo "$label" >>out/order.csv
}
one ref0
round=0
while read -r -a arms; do
    for arm in "${arms[@]}"; do one "$arm$round"; done
    round=$((round+1))
done <schedule.txt
one ref1
