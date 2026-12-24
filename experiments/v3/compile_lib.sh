#!/bin/bash
set -eu
cd "$(dirname "$0")"
test "$(stat -c %s data/s5t)" -eq 36208640
test "$(stat -c %s data/scales)" -eq 2785280
g++ -O3 -march=x86-64-v4 -ffp-contract=off -std=c++20 -fPIC -shared -fvisibility=hidden -Wl,-z,noexecstack -s library.cpp embedded.S -o libbonsai_gate_up.so
size -A libbonsai_gate_up.so > results/size.txt
