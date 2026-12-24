#include "fast.hpp"
#include <functional>
int main(int argc, char **argv) {
  Data d;
  auto q = (uint8_t *)aligned_alloc(64, d.q2.size());
  memcpy(q, d.q2.data(), d.q2.size());
  alignas(64) int8_t x[D];
  alignas(64) float y[N], ref[N];
  mt19937 gen(argc > 2 ? atoi(argv[2]) : 8344);
  vector<pair<string, function<void()>>> ops;
  ops.emplace_back("v3", [&] { run_q2(d, x, y, N); });
#define OP(l, p, s, u, b)                                                      \
  ops.emplace_back(#l "_" #p "_" #s "_" #u "_" #b, [&] {                       \
    optimized<l, p, s, u, b>(q, d.scales.data(), x, y);                        \
  });
  OP(0, 0, 1, 8, 0);
  OP(0, 0, 1, 8, 1);
  OP(0, 0, 1, 2, 0);
  OP(0, 0, 1, 2, 1);
  OP(0, 0, 0, 8, 1);
  OP(1, 0, 1, 8, 0);
  OP(1, 0, 1, 8, 1);
  OP(1, 0, 1, 2, 0);
  OP(1, 0, 1, 2, 1);
  OP(1, 2, 1, 8, 0);
  OP(1, 4, 1, 8, 0);
  OP(1, 8, 1, 8, 0);
  OP(0, 4, 1, 8, 0);
  if (argc > 2) {
    ops.resize(1);
    OP(1, 0, 1, 8, 0);
  }
  cout << "round,method,ms\n";
  for (int i = -3; i < (argc > 1 ? atoi(argv[1]) : 23); i++) {
    for (auto &v : x)
      v = i == -3 ? -128 : i == -2 ? 127 : int(gen() % 256) - 128;
    if (argc == 2 || argc == 1)
      run_q2(d, x, ref, N);
    bool first = true;
    shuffle(ops.begin(), ops.end(), gen);
    for (auto &[name, f] : ops) {
      auto a = chrono::steady_clock::now();
      f();
      double t =
          chrono::duration<double, milli>(chrono::steady_clock::now() - a)
              .count();
      if (first && argc > 2)
        memcpy(ref, y, sizeof(y));
      first = false;
      if (memcmp(y, ref, sizeof(y)))
        throw runtime_error(name);
      if (i >= 0)
        cout << i << "," << name << "," << t << "\n";
    }
  }
  free(q);
}
