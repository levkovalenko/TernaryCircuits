#!/usr/bin/env bash
# Build the pinned Prism ML source without TernaryCircuits patches.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache/prism
archive=../v17/cache/source.tar.gz
echo "3e1cf4f297a327929817df472e716f36a47ed545c88b65edcd40c6596c6162d3  $archive" | sha256sum -c -
p="$PWD/cache/prism"
tar xf "$archive" --strip-components=1 -C "$p"
cmake -S "$p" -B "$p/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
