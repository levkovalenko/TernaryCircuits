#!/bin/bash
set -eu
g++ -O3 -march=native -ffp-contract=off -std=c++17 bench.cpp -o bench
taskset -c "${CPU:-2}" ./bench "${1:-31}"
