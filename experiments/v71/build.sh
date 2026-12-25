#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
mkdir -p cache out
case "${PWD##*/}" in
    v71) python3 ../v70/configure.py "$p";;
    v72) python3 prepare.py "$p";;
    *) exit 2;;
esac
d="$p/ggml/src/ggml-cpu"
python3 ../v71/policy.py --header >"$d/pick.hpp"
sed -i '1i#include "pick.hpp"' "$d/apply.hpp"
sed -i '/GGML_ASSERT(name);/a\        if(!strcmp(name,"adaptive")) name=pick71(rows,ng,x->ne[1]);' "$d/apply.hpp"
grep -q 'name=pick71' "$d/apply.hpp"
cmake --build "$p/build" --target llama -j "${JOBS:-4}"
