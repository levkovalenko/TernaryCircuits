#!/usr/bin/env bash
# Build inside an isolated scratch tree, or reuse a v17 scratch build.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache out
if [[ $# -eq 0 ]]; then
    bash ../v17/build.sh
    p=$(ls -dt ../v17/cache/build-* | head -1)
else
    p=$1
fi
p=$(realpath "$p")
python3 install.py "$p"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
g++ -std=c++17 -O3 -march=native -I"$p/include" -I"$p/ggml/include" ../v17/bench.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" -lllama -lggml -lggml-base -lggml-cpu -o cache/bench
g++ -std=c++17 -O3 -march=native -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" test.cpp -L"$p/build/bin" -Wl,-rpath,"$p/build/bin" \
    -lggml-base -lggml-cpu -o cache/check
cache/check
