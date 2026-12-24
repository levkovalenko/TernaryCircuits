#!/usr/bin/env bash
# Build the isolated runner. Never writes into an existing llama.cpp checkout.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cache
rev=d9963a723f05424ff5608f6484d07d3b9f70c1c1
archive=cache/source.tar.gz
if [[ ! -f $archive ]]; then
    curl -fLsS "https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/$rev" -o "$archive.tmp"
    mv "$archive.tmp" "$archive"
fi
echo "3e1cf4f297a327929817df472e716f36a47ed545c88b65edcd40c6596c6162d3  $archive" | sha256sum -c -
p=$(mktemp -d "$PWD/cache/build-XXXXXX")
tar xf "$archive" --strip-components=1 -C "$p"
python3 install.py "$p"
cmake -S "$p" -B "$p/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
bash compile.sh "$p"
bash test.sh "$p"
