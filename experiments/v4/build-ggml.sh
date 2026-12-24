#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
rev=d9963a723f05424ff5608f6484d07d3b9f70c1c1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fLsS "https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/$rev" -o "$work/source.tar.gz"
echo "3e1cf4f297a327929817df472e716f36a47ed545c88b65edcd40c6596c6162d3  $work/source.tar.gz" | sha256sum -c -
tar xf "$work/source.tar.gz" --strip-components=1 -C "$work"
cmake -S "$work" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$work/build" --target ggml -j "${JOBS:-4}"
mkdir -p lib
cp -L "$work"/build/bin/libggml-{base,cpu}.so.0 lib/
bash build.sh
