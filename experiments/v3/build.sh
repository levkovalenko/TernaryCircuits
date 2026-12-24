#!/bin/bash
set -eu
g++ -O3 -march=native -ffp-contract=off -std=c++20 measure.cpp -o measure
