#define GROUP_ONLY
#include "bench.cpp"
extern "C" void gate0(const int32_t *, int32_t *, int32_t *);
static void native(const Data &, int g, const int8_t *x, int32_t *y) {
  if (g != 0)
    throw runtime_error("gate0 only");
  alignas(64) int32_t input[128];
  static thread_local int32_t temp[320000];
  for (int i = 0; i < 128; i++)
    input[i] = x[i];
  gate0(input, y, temp);
}
int main() {
  Data d;
  vector<pair<string, Op>> tests = {
      {"int8", ref},  {"vnni", dot<false>}, {"q2", dot<true>}, {"lut8", lut8},
      {"lut3", lut3}, {"dag", dag},         {"native", native}};
  vector<int8_t> x(K);
  vector<int32_t> expected(M), got(M);
  mt19937 gen(97);
  auto randomize = [&]() {
    for (auto &v : x)
      v = int(gen() % 256) - 128;
  };
  for (int i = 0; i < K + 12; ++i) {
    randomize();
    if (i < K) {
      fill(x.begin(), x.end(), 0);
      x[i] = 1;
    }
    if (i == K || i == K + 1)
      fill(x.begin(), x.end(), i == K ? -128 : 127);
    ref(d, 0, x.data(), expected.data());
    for (auto &[name, op] : tests) {
      op(d, 0, x.data(), got.data());
      if (got != expected)
        throw runtime_error("incorrect group: " + name);
    }
  }
  cerr << "128 basis vectors, two extreme and ten random inputs verified.\n";
  cout << "round,method,microseconds,checksum\n";
  for (int i = -3; i < 51; i++) {
    randomize();
    ref(d, 0, x.data(), expected.data());
    shuffle(tests.begin(), tests.end(), gen);
    for (auto &[name, op] : tests) {
      op(d, 0, x.data(), got.data());
      int reps = 12;
      auto begin = chrono::steady_clock::now();
      for (int j = 0; j < reps; j++) {
        op(d, 0, x.data(), got.data());
        asm volatile("" ::: "memory");
      }
      auto end = chrono::steady_clock::now();
      if (got != expected)
        throw runtime_error("incorrect timing run");
      double us = chrono::duration<double, micro>(end - begin).count() / reps;
      if (i >= 0)
        printf("%d,%s,%.4f,%ld\n", i, name.c_str(), us,
               accumulate(got.begin(), got.end(), 0L));
    }
  }
}
