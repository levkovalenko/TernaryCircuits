#!/usr/bin/env bash
# Reuse the frozen V71 choice. No policy fitting in this series.
set -euo pipefail
cd "$(dirname "$0")/.."
p="$PWD/v17/cache/leader"
archive=v17/cache/source.tar.gz
echo "3e1cf4f297a327929817df472e716f36a47ed545c88b65edcd40c6596c6162d3  $archive" | sha256sum -c -
mkdir -p "$p"
tar xf "$archive" --strip-components=1 -C "$p"
python3 v31/synth.py
python3 v70/configure.py "$p"
d="$p/ggml/src/ggml-cpu"
cp v71/out/pick.hpp "$d/"
sed -i '1i#include "pick.hpp"' "$d/apply.hpp"
sed -i '/GGML_ASSERT(name);/a\        if(!strcmp(name,"adaptive")) name=pick71(rows,ng,x->ne[1]);' "$d/apply.hpp"
grep -q 'name=pick71' "$d/apply.hpp"
cmake -S "$p" -B "$p/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
