#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
constexpr int M = 17408, N = 2 * M, G = 40, K = 128, B = 32;
template <typename T> vector<T> read_data(string name, size_t count) {
  ifstream f("data/" + name, ios::binary | ios::ate);
  if (!f || static_cast<size_t>(f.tellg()) != count * sizeof(T))
    throw runtime_error(name);
  f.seekg(0);
  vector<T> out(count);
  if (!f.read((char *)out.data(), count * sizeof(T)))
    throw runtime_error("Short read");
  return out;
}
struct Data {
  vector<uint16_t> scales = read_data<uint16_t>("scales", G *N);
  vector<uint8_t> q2 = read_data<uint8_t>("q2", G * N * 32);
};
using Kernel = void (*)(const Data &, const int8_t *, float *, int);
inline __m512 scales16(const uint16_t *s) {
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)s));
}
inline void add16(float *z, __m512 scale, __m512i acc) {
  _mm512_storeu_ps(
      z, _mm512_add_ps(_mm512_loadu_ps(z),
                       _mm512_mul_ps(scale, _mm512_cvtepi32_ps(acc))));
}
inline void run_q2(const Data &d, const int8_t *x, float *y, int rows) {
  fill_n(y, rows, 0.f);
  for (int g = 0; g < G; g++) {
    auto a = x + g * K;
    auto correction = _mm512_set1_epi32(-accumulate(a, a + K, 0));
    __m512i b[32];
    for (int j = 0; j < 32; j++)
      b[j] = _mm512_broadcastd_epi32(_mm_loadu_si32(a + 4 * j));
    for (int r = 0; r < rows; r += 16) {
      auto p = d.q2.data() + (g * N + r) * 32;
      __m512i acc[4] = {correction};
      for (int k = 0; k < 8; k++) {
        auto v = _mm512_loadu_si512(p + 64 * k);
#pragma GCC unroll 4
        for (int h = 0; h < 4; h++) {
          auto w = _mm512_srli_epi16(v, h * 2) & _mm512_set1_epi8(3);
          acc[h] = _mm512_dpbusd_epi32(acc[h], w, b[4 * k + h]);
        }
      }
      auto sum = _mm512_add_epi32(_mm512_add_epi32(acc[0], acc[1]),
                                  _mm512_add_epi32(acc[2], acc[3]));
      add16(y + r, scales16(d.scales.data() + g * N + r), sum);
    }
  }
}
