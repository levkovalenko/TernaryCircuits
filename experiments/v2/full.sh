#!/bin/bash
set -eu
g++ -O3 -march=native -ffp-contract=off -std=c++17 full.cpp compiled/*.o -o full
size -t compiled/s*.o | tail -1 > v2/bytes.txt
size -t compiled/v*.o | tail -1 >> v2/bytes.txt
taskset -c "${CPU:-2}" ./full > v2/full.csv
