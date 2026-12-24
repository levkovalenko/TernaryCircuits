#!/usr/bin/env bash
# Keep the mode orders balanced across process launches.
set -euo pipefail
source "$(dirname "$0")/runner.sh"
run_mode v19 2 2
run_mode stock 2 2
run_mode vnni 2 2
run_mode stock 3 2
run_mode vnni 3 2
run_mode v19 3 2
run_mode vnni 4 2
run_mode v19 4 2
run_mode stock 4 2
