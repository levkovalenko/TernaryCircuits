#include "kernels.hpp"
extern "C" int bonsai_gate_up(const int8_t *, int, float *);
extern "C" int bonsai_gate_up_fast(const int8_t *, int, float *);
void compact1(const Data &, const int8_t *x, float *y, int) {
  if (bonsai_gate_up(x, 1, y))
    throw runtime_error("batch1");
}
void compact32(const Data &, const int8_t *x, float *y, int) {
  if (bonsai_gate_up(x, 32, y))
    throw runtime_error("batch32");
}
void fast32(const Data &, const int8_t *x, float *y, int) {
  if (bonsai_gate_up_fast(x, 32, y))
    throw runtime_error("fast32");
}
int main() {
  Data d;
  vector<int8_t> x(B * G * K);
  vector<float> expected(B * N), out(B * N);
  const int seed = 1777;
  mt19937 gen(seed);
  cout << "seed,batch,rows,round,method,us,checksum\n";
  for (int batch : {1, 32}) {
    vector<pair<string, Kernel>> ops;
    if (batch == 1)
      ops = {{"vnni", run_q2}, {"compact1", compact1}};
    else
      ops = {
          {"vnni8", vnni<32, 8>}, {"compact32", compact32}, {"fast32", fast32}};
    for (int i = -3; i < 63; i++) {
      for (auto &v : x)
        v = int(gen() % 256) - 128;
      shuffle(ops.begin(), ops.end(), gen);
      bool initial = true;
      for (auto &[name, op] : ops) {
        auto a = chrono::steady_clock::now();
        op(d, x.data(), out.data(), N);
        auto b = chrono::steady_clock::now();
        if (initial) {
          copy_n(out.data(), N * batch, expected.data());
          initial = false;
        } else if (memcmp(expected.data(), out.data(),
                          sizeof(float) * N * batch))
          throw runtime_error(name);
        auto dt = chrono::duration<double, micro>(b - a).count();
        if (i >= 0)
          printf("%d,%d,%d,%d,%s,%.3f,%.12g\n", seed, batch, N, i, name.c_str(),
                 dt, accumulate(out.begin(), out.begin() + N * batch, 0.));
        else if (i == -3)
          cerr << name << " first call (us) " << dt << "\n";
      }
    }
  }
}
