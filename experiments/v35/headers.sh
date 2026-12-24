#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
python3 ../v34/generate.py >cache/group34.hpp
python3 generate.py >cache/group35.hpp
