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
constexpr int power(int k) {
  int n = 1;
  while (k-- > 0)
    n *= 3;
  return n;
}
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
  vector<int8_t> ref = read_data<int8_t>("ref", G * N * K);
  vector<uint16_t> scales = read_data<uint16_t>("scales", G *N);
  vector<uint8_t> q2 = read_data<uint8_t>("q2", G * N * 32);
  vector<uint16_t> lut3 = read_data<uint16_t>("lut3", G * N * 14);
  vector<uint8_t> s4 = read_data<uint8_t>("s4", G * N * 32);
  vector<uint8_t> s5 = read_data<uint8_t>("s5", G * N * 26);
  vector<uint8_t> s5t = read_data<uint8_t>("s5t", G * N * 26);
  vector<uint16_t> s6 = read_data<uint16_t>("s6", G * N * 22);
  vector<uint16_t> s8 = read_data<uint16_t>("s8", G * N * 16);
  Data() {
    if (*max_element(s4.begin(), s4.end()) >= 81 ||
        *max_element(s5.begin(), s5.end()) >= 243 ||
        *max_element(s6.begin(), s6.end()) >= 729 ||
        *max_element(s8.begin(), s8.end()) >= 6561)
      throw runtime_error("Invalid selection");
    for (int i = 0; i < G * N; i++)
      if (s5[26 * i + 25] >= 27 || s6[22 * i + 21] >= 9)
        throw runtime_error("Invalid tail");
  }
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
template <int Batch, int Tile, bool Reorder = false>
void vnni(const Data &d, const int8_t *x, float *y, int rows) {
  fill_n(y, rows * Batch, 0.f);
  for (int g = 0; g < G; g++) {
    const auto scale = d.scales.data() + g * N;
    alignas(64) int32_t tx[32][Batch];
    if constexpr (Reorder) {
      for (int j = 0; j < Batch; j++)
        for (int k = 0; k < 32; k++)
          memcpy(&tx[k][j], x + (j * G + g) * K + 4 * k, 4);
    }
    const auto group = d.q2.data() + g * N * 32;
    for (int t = 0; t < Batch; t += Tile) {
      int correction[Tile];
      for (int j = 0; j < Tile; j++) {
        auto a = x + ((t + j) * G + g) * K;
        correction[j] = -accumulate(a, a + K, 0);
      }
      for (int r = 0; r < rows; r += 16) {
        __m512i acc[Tile];
#pragma GCC unroll 16
        for (int j = 0; j < Tile; j++)
          acc[j] = _mm512_set1_epi32(correction[j]);
        for (int k = 0; k < 8; k++) {
          auto v = _mm512_loadu_si512(group + r * 32 + 64 * k);
#pragma GCC unroll 4
          for (int h = 0; h < 4; h++) {
            auto w = _mm512_srli_epi16(v, h * 2) & _mm512_set1_epi8(3);
#pragma GCC unroll 16
            for (int j = 0; j < Tile; j++) {
              auto a = Reorder
                           ? _mm512_set1_epi32(tx[4 * k + h][t + j])
                           : _mm512_broadcastd_epi32(_mm_loadu_si32(
                                 x + ((t + j) * G + g) * K + 16 * k + 4 * h));
              acc[j] = _mm512_dpbusd_epi32(acc[j], w, a);
            }
          }
        }
        auto s = scales16(scale + r);
#pragma GCC unroll 16
        for (int j = 0; j < Tile; j++)
          add16(y + (t + j) * rows + r, s, acc[j]);
      }
    }
  }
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
inline void add32(float *y, __m512i v, __m512 a, __m512 b) {
  add16(y, a, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v)));
  add16(y + 16, b, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v, 1)));
}
inline __m512i triple(const int8_t *x, int len) {
  alignas(64) int16_t table[32] = {};
  for (int i = 0; i < (len == 3 ? 27 : 9); i++)
    table[i] = (i % 3 - 1) * x[0] + (i / 3 % 3 - 1) * x[1] +
               (len == 3 ? (i / 9 - 1) * x[2] : 0);
  return _mm512_load_si512(table);
}
inline void run_lut3(const Data &d, const int8_t *x, float *y, int rows) {
  fill_n(y, rows, 0.f);
  for (int g = 0; g < G; g++) {
    __m512i t[43];
    for (int j = 0; j < 43; j++)
      t[j] = triple(x + g * K + 3 * j, j == 42 ? 2 : 3);
    auto p = d.lut3.data() + g * N * 14;
    for (int r = 0; r < rows; r += 32, p += 14 * 32) {
      __m512i a = _mm512_setzero_si512(), b = a, c = a, tail = a;
#pragma GCC unroll 14
      for (int k = 0; k < 14; k++) {
        auto v = _mm512_loadu_si512(p + k * 32);
        a = _mm512_add_epi16(a, _mm512_permutexvar_epi16(v, t[k * 3]));
        b = _mm512_add_epi16(
            b, _mm512_permutexvar_epi16(_mm512_srli_epi16(v, 5), t[k * 3 + 1]));
        c = _mm512_add_epi16(c, _mm512_permutexvar_epi16(
                                    _mm512_srli_epi16(v, 10), t[k * 3 + 2]));
        if (k < 4)
          tail |= _mm512_slli_epi16(_mm512_srli_epi16(v, 15), k);
      }
      auto v = _mm512_add_epi16(
          _mm512_add_epi16(a, b),
          _mm512_add_epi16(c, _mm512_permutexvar_epi16(tail, t[42])));
      auto s = d.scales.data() + g * N + r;
      add32(y + r, v, scales16(s), scales16(s + 16));
    }
  }
}
// 228*c / 2048 recovers floor(c/9); bits 6..10 identify the remainder.
template <class Model = Data>
inline void run_split5(const Model &d, const int8_t *x, float *y, int rows) {
  fill_n(y, rows, 0.f);
  for (int g = 0; g < G; g++) {
    __m512i hi[25], lo[25];
    for (int i = 0; i < 25; i++) {
      auto a = x + g * K + 5 * i;
      hi[i] = triple(a + 2, 3);
      alignas(64) int16_t t[32] = {};
      for (int r = 0; r < 9; r++) {
        auto v = (r % 3 - 1) * a[0] + (r / 3 - 1) * a[1];
        for (int k = (228 * r) >> 6; k <= ((228 * r + 104) >> 6); k++)
          t[k] = v;
      }
      lo[i] = _mm512_load_si512(t);
    }
    auto end = triple(x + g * K + 125, 3);
    for (int r = 0; r < rows; r += 32) {
      auto p = d.s5t.data() + (g * N + r) * 26;
      __m512i a = _mm512_setzero_si512(), b = a;
#pragma GCC unroll 25
      for (int i = 0; i < 25; i++) {
        auto idx = _mm512_cvtepu8_epi16(
            _mm256_loadu_si256((const __m256i *)(p + i * 32)));
        auto val = _mm512_mullo_epi16(idx, _mm512_set1_epi16(228));
        a = _mm512_add_epi16(
            a, _mm512_permutexvar_epi16(_mm512_srli_epi16(val, 11), hi[i]));
        b = _mm512_add_epi16(
            b, _mm512_permutexvar_epi16(_mm512_srli_epi16(val, 6), lo[i]));
      }
      auto idx = _mm512_cvtepu8_epi16(
          _mm256_loadu_si256((const __m256i *)(p + 25 * 32)));
      auto v = _mm512_add_epi16(_mm512_add_epi16(a, b),
                                _mm512_permutexvar_epi16(idx, end));
      auto s = d.scales.data() + g * N + r;
      add32(y + r, v, scales16(s), scales16(s + 16));
    }
  }
}
struct alignas(64) Block {
  __m512i v;
};
template <int k> inline auto codes(const auto &d) {
  if constexpr (k == 4)
    return d.s4.data();
  if constexpr (k == 5)
    return d.s5.data();
  if constexpr (k == 6)
    return d.s6.data();
  if constexpr (k == 8)
    return d.s8.data();
}
// Build a block diagonal ternary dictionary. Centered index 0 is the zero
// vector.
template <int k> inline void build_table(const int8_t *x, int g, Block *table) {
  constexpr int stride = power(k), parts = (K + k - 1) / k;
  alignas(64) int16_t inp[K][B];
  for (int j = 0; j < B; j++)
    for (int i = 0; i < K; i++)
      inp[i][j] = x[(j * G + g) * K + i];
  for (int t = 0; t < parts; t++) {
    int n = min(k, K - t * k);
    Block *mid = table + t * stride + power(n) / 2;
    mid[0].v = _mm512_setzero_si512();
    for (int i = 0, p = 1; i < n; i++, p *= 3) {
      auto a = _mm512_load_si512(inp[t * k + i]);
      mid[p].v = a;
      mid[-p].v = _mm512_sub_epi16(_mm512_setzero_si512(), a);
      for (int j = 1; j <= p / 2; j++) {
        auto u = _mm512_add_epi16(a, mid[j].v);
        auto v = _mm512_sub_epi16(a, mid[j].v);
        mid[p + j].v = u;
        mid[p - j].v = v;
        mid[-p - j].v = _mm512_sub_epi16(_mm512_setzero_si512(), u);
        mid[-p + j].v = _mm512_sub_epi16(_mm512_setzero_si512(), v);
      }
    }
  }
}
template <int k, int Step = 1>
inline __m512i combine(const Block *t, const auto *idx) {
  constexpr int stride = power(k), parts = (K + k - 1) / k;
  __m512i acc[4];
#pragma GCC unroll 4
  for (int i = 0; i < 4; i++)
    acc[i] = t[i * stride + idx[i * Step]].v;
#pragma GCC unroll 32
  for (int i = 4; i < parts; i++)
    acc[i % 4] = _mm512_add_epi16(acc[i % 4], t[i * stride + idx[i * Step]].v);
  return _mm512_add_epi16(_mm512_add_epi16(acc[0], acc[1]),
                          _mm512_add_epi16(acc[2], acc[3]));
}
template <int k, bool Same = false, class Model = Data>
void sparse(const Model &d, const int8_t *x, float *y, int rows) {
  constexpr int parts = (K + k - 1) / k;
  static thread_local vector<Block> table(parts * power(k));
  static thread_local vector<float> tmp(N * B);
  auto t = table.data();
  float *dest = tmp.data();
  fill_n(dest, rows * B, 0.f);
  auto src = [&]() {
    if constexpr (Same) {
      static_assert(k == 5);
      return d.s5t.data();
    } else
      return codes<k>(d);
  }();
  for (int g = 0; g < G; g++) {
    build_table<k>(x, g, t);
    auto p = src + g * N * parts;
    for (int r = 0; r < rows; r++, p += parts) {
      __m512i v;
      if constexpr (Same)
        v = combine<k, 32>(t, src + g * N * parts + (r / 32) * 32 * parts +
                                  (r % 32));
      else
        v = combine<k>(t, p);
      auto s = _mm512_set1_ps(_cvtsh_ss(d.scales[g * N + r]));
      add32(dest + r * B, v, s, s);
    }
  }
  for (int r = 0; r < rows; r += 32)
    for (int j = 0; j < B; j++)
      for (int i = r; i < r + 32; i++)
        y[j * rows + i] = dest[i * B + j];
}
