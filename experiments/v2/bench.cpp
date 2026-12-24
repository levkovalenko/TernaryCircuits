// CPU projection microbenchmark. Fixed shapes, common post-Hadamard int8 input.
// g++ -O3 -march=native -ffp-contract=off -std=c++17 bench.cpp -o bench
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;
constexpr int M = 17408, G = 40, K = 128;
template <class T> vector<T> read_file(string file, size_t size = 0) {
  ifstream f("layout/" + file, ios::binary | ios::ate);
  if (!f || f.tellg() % sizeof(T))
    throw runtime_error(file);
  size_t items = size_t(f.tellg()) / sizeof(T);
  if (size && items != size)
    throw runtime_error("Wrong size " + file);
  vector<T> x(items);
  f.seekg(0);
  if (!f.read((char *)x.data(), sizeof(T) * x.size()))
    throw runtime_error("Read failed");
  return x;
}
struct Data {
  vector<int8_t> ref = read_file<int8_t>("ref", M * G * K);
  vector<uint8_t> vnni = read_file<uint8_t>("vnni", M * G * K);
  vector<uint8_t> q2 = read_file<uint8_t>("q2", M * G * 32);
  vector<uint16_t> lut8 = read_file<uint16_t>("lut8", M * G * 16);
  vector<uint16_t> lut3 = read_file<uint16_t>("lut3", M * G * 14);
  vector<int32_t> dag = read_file<int32_t>("dag");
  vector<float> scale = read_file<float>("scale", M *G);
  array<const int32_t *, G> graphs{};
  Data() {
    size_t off = 0;
    for (int i = 0; i < G; ++i) {
      graphs[i] = dag.data() + off;
      int n = dag.at(off);
      if (n < 1 || n > 400000 || off + 1 + 2 * n + M > dag.size())
        throw runtime_error("dag length");
      for (int j = 0; j < 2 * n + M; j++) {
        int limit = K + min(j / 2, n);
        int r = dag.at(off + 1 + j);
        if (r < -limit || r > limit)
          throw runtime_error("bad dag");
      }
      off += 1 + 2 * n + M;
    }
    if (off != dag.size() || *max_element(lut8.begin(), lut8.end()) > 6560)
      throw runtime_error("bad layout");
  }
};
using Op = void (*)(const Data &, int, const int8_t *, int32_t *);
static void ref(const Data &d, int g, const int8_t *x, int32_t *y) {
  auto p = d.ref.data() + g * M * K;
  for (int r = 0; r < M; r++, p += K) {
    int sum = 0;
    for (int j = 0; j < K; j++)
      sum += x[j] * int(p[j]);
    y[r] = sum;
  }
}
template <bool Packed>
static void dot(const Data &d, int g, const int8_t *x, int32_t *y) {
  const auto p =
      (Packed ? d.q2.data() : d.vnni.data()) + g * M * (Packed ? 32 : 128);
  __m512i correction = _mm512_set1_epi32(-accumulate(x, x + 128, 0));
  __m512i ones = _mm512_set1_epi8(3);
  __m512i broadcast[32];
  for (int k = 0; k < 32; k++)
    broadcast[k] = _mm512_broadcastd_epi32(_mm_loadu_si32(x + 4 * k));
  for (int r = 0; r < M; r += 16) {
    const auto row = p + r * (Packed ? 32 : 128);
    __m512i a = correction, b = _mm512_setzero_si512(), c = b, e = b;
    for (int k = 0; k < 8; k++) {
      if constexpr (Packed) {
        auto v = _mm512_loadu_si512(row + k * 64);
        a = _mm512_dpbusd_epi32(a, v & ones, broadcast[4 * k]);
        b = _mm512_dpbusd_epi32(b, _mm512_srli_epi16(v, 2) & ones,
                                broadcast[4 * k + 1]);
        c = _mm512_dpbusd_epi32(c, _mm512_srli_epi16(v, 4) & ones,
                                broadcast[4 * k + 2]);
        e = _mm512_dpbusd_epi32(e, _mm512_srli_epi16(v, 6) & ones,
                                broadcast[4 * k + 3]);
      } else {
        auto ptr = row + k * 256;
        a = _mm512_dpbusd_epi32(a, _mm512_loadu_si512(ptr), broadcast[4 * k]);
        b = _mm512_dpbusd_epi32(b, _mm512_loadu_si512(ptr + 64),
                                broadcast[4 * k + 1]);
        c = _mm512_dpbusd_epi32(c, _mm512_loadu_si512(ptr + 128),
                                broadcast[4 * k + 2]);
        e = _mm512_dpbusd_epi32(e, _mm512_loadu_si512(ptr + 192),
                                broadcast[4 * k + 3]);
      }
    }
    _mm512_storeu_si512(y + r, _mm512_add_epi32(_mm512_add_epi32(a, b),
                                                _mm512_add_epi32(c, e)));
  }
}
static void dag(const Data &d, int g, const int8_t *x, int32_t *y) {
  static thread_local int32_t slot[400129];
  for (int i = 0; i < K; i++)
    slot[1 + i] = x[i];
  auto p = d.graphs[g];
  int n = *p++;
  auto get = [](int ref) {
    int mask = ref >> 31;
    return (slot[abs(ref)] ^ mask) - mask;
  };
  for (int i = 0; i < n; ++i, p += 2)
    slot[129 + i] = get(p[0]) + get(p[1]);
  for (int i = 0; i < M; i++)
    y[i] = get(p[i]);
}
static void lut8(const Data &d, int g, const int8_t *x, int32_t *y) {
  alignas(64) int16_t table[16][6561];
  // Center at 3280. For every j, make one new side and mirror by sign.
  for (int s = 0; s < 16; s++) {
    auto t = table[s] + 3280;
    t[0] = 0;
    for (int k = 0, p = 1; k < 8; k++, p *= 3) {
      int a = x[s * 8 + k];
      for (int j = -p / 2; j <= p / 2; j++) {
        int v = a + t[j];
        t[p + j] = v;
        t[-p - j] = -v;
      }
    }
  }
  auto idx = d.lut8.data() + g * M * 16;
  for (int r = 0; r < M; r++, idx += 16) {
    int sum = 0;
#pragma GCC unroll 16
    for (int k = 0; k < 16; k++)
      sum += table[k][idx[k]];
    y[r] = sum;
  }
}
static void lut3(const Data &d, int g, const int8_t *x, int32_t *y) {
  __m512i t[43];
  for (int k = 0; k < 43; k++) {
    alignas(64) int16_t row[32] = {};
    int a = x[k * 3], b = x[k * 3 + 1];
    for (int h = 0; h < (k == 42 ? 1 : 3); h++) {
      int c = k == 42 ? 0 : (h - 1) * x[k * 3 + 2];
      for (int j = 0; j < 3; j++) {
        int u = c + (j - 1) * b;
        row[9 * h + 3 * j] = u - a;
        row[9 * h + 3 * j + 1] = u;
        row[9 * h + 3 * j + 2] = u + a;
      }
    }
    t[k] = _mm512_load_si512(row);
  }
  auto p = d.lut3.data() + g * M * 14;
  for (int r = 0; r < M; r += 32, p += 14 * 32) {
    __m512i a = _mm512_setzero_si512(), b = a, c = a, tail = a;
#pragma GCC unroll 14
    for (int k = 0; k < 14; k++) {
      auto v = _mm512_loadu_si512(p + k * 32);
      a = _mm512_add_epi16(a, _mm512_permutexvar_epi16(v, t[k * 3]));
      b = _mm512_add_epi16(
          b, _mm512_permutexvar_epi16(_mm512_srli_epi16(v, 5), t[k * 3 + 1]));
      c = _mm512_add_epi16(
          c, _mm512_permutexvar_epi16(_mm512_srli_epi16(v, 10), t[k * 3 + 2]));
      if (k < 4)
        tail |= _mm512_slli_epi16(_mm512_srli_epi16(v, 15), k);
    }
    auto s = _mm512_add_epi16(
        _mm512_add_epi16(a, b),
        _mm512_add_epi16(c, _mm512_permutexvar_epi16(tail, t[42])));
    _mm512_storeu_si512(y + r,
                        _mm512_cvtepi16_epi32(_mm512_castsi512_si256(s)));
    _mm512_storeu_si512(y + r + 16,
                        _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s, 1)));
  }
}
static void run(const Data &d, Op op, const int8_t *x, float *y) {
  alignas(64) int32_t z[M];
  fill_n(y, M, 0.f);
  for (int g = 0; g < G; g++) {
    op(d, g, x + g * K, z);
    for (int r = 0; r < M; r++)
      y[r] += d.scale[g * M + r] * z[r];
  }
}
#ifndef GROUP_ONLY
int main(int argc, char **argv) {
  Data d;
  vector<pair<string, Op>> tests = {{"int8", ref},     {"vnni", dot<false>},
                                    {"q2", dot<true>}, {"lut8", lut8},
                                    {"lut3", lut3},    {"dag", dag}};
  vector<int8_t> x(G * K);
  vector<int32_t> expected(M), got(M);
  vector<float> y(M), oracle(M);
  mt19937 gen(42);
  auto randomize = [&]() {
    for (auto &v : x)
      v = int(gen() % 256) - 128;
  };
  for (int i = 0; i < 6; i++) {
    randomize();
    if (i < 3)
      fill(x.begin(), x.end(), i == 0 ? -128 : i == 1 ? 127 : 0);
    if (i == 3)
      for (size_t j = 0; j < x.size(); j++)
        x[j] = j % 2 ? 127 : -128;
    for (int g = 0; g < G; g++) {
      ref(d, g, x.data() + K * g, expected.data());
      for (auto &[name, op] : tests) {
        op(d, g, x.data() + K * g, got.data());
        if (got != expected)
          throw runtime_error("incorrect group: " + name);
      }
    }
    run(d, ref, x.data(), oracle.data());
    for (auto &[name, op] : tests) {
      run(d, op, x.data(), y.data());
      if (y != oracle)
        throw runtime_error("incorrect projection: " + name);
    }
  }
  cerr << "Exact int32 and FP32 checks passed on six inputs.\n";
  int rounds = argc == 2 ? stoi(argv[1]) : 31;
  cout << "round,method,microseconds,checksum\n";
  for (int i = -3; i < rounds; i++) {
    randomize();
    shuffle(tests.begin(), tests.end(), gen);
    for (auto &[name, op] : tests) {
      auto begin = chrono::steady_clock::now();
      run(d, op, x.data(), y.data());
      auto end = chrono::steady_clock::now();
      auto us = chrono::duration<double, micro>(end - begin).count();
      double sum = accumulate(y.begin(), y.end(), 0.);
      if (i >= 0)
        printf("%d,%s,%.3f,%.12g\n", i, name.c_str(), us, sum);
    }
  }
}
#endif
