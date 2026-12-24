#include "kernels.hpp"
void reference(const Data &d, const int8_t *x, float *y, int rows, int batch) {
  for (int b = 0; b < batch; b++) {
    fill_n(y + b * rows, rows, 0.f);
    for (int g = 0; g < G; g++)
      for (int r = 0; r < rows; r++) {
        int32_t sum = 0;
        auto p = d.ref.data() + (g * N + r) * K;
        auto a = x + (b * G + g) * K;
        for (int j = 0; j < K; j++)
          sum += int(p[j]) * int(a[j]);
        y[b * rows + r] += _cvtsh_ss(d.scales[g * N + r]) * sum;
      }
  }
}
int main(int argc, char **argv) {
  Data d;
  vector<int8_t> x(B * G * K);
  vector<float> expected(B * N), out(B * N);
  const int rounds = argc > 1 ? stoi(argv[1]) : 31;
  const int seed = argc > 2 ? stoi(argv[2]) : 42;
  mt19937 gen(seed);
  cout << "seed,batch,rows,round,method,us,checksum\n";
  for (int batch : {1, 32})
    for (int rows : {M, N}) {
      vector<pair<string, Kernel>> ops;
      if (batch == 1)
        ops = {
            {"vnni", run_q2}, {"lut3", run_lut3}, {"split5", run_split5<Data>}};
      else
        ops = {{"vnni8", vnni<32, 8>},
               {"vnni16", vnni<32, 16>},
               {"vnniT8", vnni<32, 8, true>},
               {"vnniT16", vnni<32, 16, true>},
               {"shared5", sparse<5, true, Data>},
               {"s4", sparse<4, false, Data>},
               {"s5", sparse<5, false, Data>},
               {"s6", sparse<6, false, Data>},
               {"s8", sparse<8, false, Data>}};
      for (int r = -3; r < rounds; r++) {
        for (auto &v : x)
          v = r == -3 ? -128 : r == -2 ? 127 : int(gen() % 256) - 128;
        if (r < 0)
          reference(d, x.data(), expected.data(), rows, batch);
        shuffle(ops.begin(), ops.end(), gen);
        bool first = r >= 0;
        for (auto &[name, op] : ops) {
          auto a = chrono::steady_clock::now();
          op(d, x.data(), out.data(), rows);
          auto b = chrono::steady_clock::now();
          if (first) {
            copy_n(out.data(), rows * batch, expected.data());
            first = false;
          } else if (memcmp(expected.data(), out.data(),
                            sizeof(float) * rows * batch))
            throw runtime_error(name + " failed");
          if (r >= 0)
            printf("%d,%d,%d,%d,%s,%.3f,%.12g\n", seed, batch, rows, r,
                   name.c_str(), chrono::duration<double, micro>(b - a).count(),
                   accumulate(out.begin(), out.begin() + rows * batch, 0.));
        }
      }
      cerr << "OK " << batch << " " << rows << "\n";
    }
}
