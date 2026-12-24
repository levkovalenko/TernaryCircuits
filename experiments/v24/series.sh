#!/usr/bin/env bash
# v23/runner.sh resolves its output directory from the calling script ($0).
set -euo pipefail
source "$(dirname "$0")/../v23/runner.sh"
echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $model" | sha256sum -c -
ln -sf "$(realpath ../v23/cache/bench)" cache/bench
for mode in v20 v21 v20c v21c; do run_mode "$mode" 1 2; done
for mode in v21c v20c v21 v20; do run_mode "$mode" 2 2; done
for mode in v21 v21c v20 v20c; do run_mode "$mode" 3 2; done
