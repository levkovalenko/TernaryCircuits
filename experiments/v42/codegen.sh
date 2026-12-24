#!/usr/bin/env bash
set -euo pipefail
p=$(realpath "$1")
cd "$(dirname "$0")"
mkdir -p out cache
python3 generate.py >cache/kernel42.hpp
g++ -std=c++17 -O3 -march=native -Icache -I"$p/ggml/include" -I"$p/ggml/src" \
    -I"$p/ggml/src/ggml-cpu" -c codegen.cpp -o cache/codegen.o
{
    g++ -dumpfullversion
    for f in decode_v39 decode_v42; do
        echo "$f"
        objdump -d --no-show-raw-insn --disassemble="$f" cache/codegen.o | awk '/^ *[[:xdigit:]]+:/ {print $2}' | sort | uniq -c
    done
} | tee out/codegen.txt
