set -e
P=$PWD/prism
V=$PWD/graph/v3
g++ -std=c++20 -O3 -march=native -ffp-contract=off -I$V -I$P/ggml/include prism_test.cpp -L$P/build/bin -L$V -Wl,-rpath,$P/build/bin:$V -lggml-cpu -lggml-base -lbonsai_gate_up -o prism_test
cd $V
taskset -c 2 ../../prism_test
