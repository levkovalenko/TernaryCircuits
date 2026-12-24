#pragma once
#include "base.hpp"
constexpr int D = K * G;
template <int h, bool late> inline __m512i extract(__m512i v) {
  if constexpr (late)
    return v & _mm512_set1_epi8(3 << (2 * h));
  else
    return _mm512_srli_epi16(v, 2 * h) & _mm512_set1_epi8(3);
}
template <bool late>
inline __m512i combine(__m512i a, __m512i b, __m512i c, __m512i d) {
  if constexpr (late) {
    b = _mm512_srai_epi32(b, 2);
    c = _mm512_srai_epi32(c, 4);
    d = _mm512_srai_epi32(d, 6);
  }
  return _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d));
}
template <bool late, int pf, int split, int unroll, bool direct>
void optimized(const uint8_t *__restrict q, const uint16_t *__restrict s,
               const int8_t *__restrict x, float *__restrict y, int rows = N) {
  fill_n(y, rows, 0.f);
  for (int g = 0; g < G; g++) {
    auto a = x + g * K;
    auto correction = _mm512_set1_epi32(-accumulate(a, a + K, 0));
    __m512i b[32];
    if constexpr (!direct)
      for (int j = 0; j < 32; j++)
        b[j] = _mm512_broadcastd_epi32(_mm_loadu_si32(a + 4 * j));
    for (int r = 0; r < rows; r += 16) {
      auto p = q + (g * rows + r) * 32;
      if constexpr (pf > 0) {
        if (r + pf * 16 < rows)
          for (int j = 0; j < 8; j++)
            _mm_prefetch(p + 512 * pf + 64 * j, _MM_HINT_T0);
      }
      __m512i z[4] = {correction};
      auto body = [&](int k) {
        auto v = _mm512_loadu_si512(p + 64 * k);
        auto apply = [&]<int h>() {
          __m512i act =
              direct
                  ? _mm512_broadcastd_epi32(_mm_loadu_si32(a + 16 * k + 4 * h))
                  : b[4 * k + h];
          int i = split ? h : k % 4;
          z[i] = _mm512_dpbusd_epi32(z[i], extract<h, late>(v), act);
        };
        apply.template operator()<0>();
        apply.template operator()<1>();
        apply.template operator()<2>();
        apply.template operator()<3>();
      };
      if constexpr (unroll == 8) {
#pragma GCC unroll 8
        for (int k = 0; k < 8; k++)
          body(k);
      } else {
#pragma GCC unroll 2
        for (int k = 0; k < 8; k++)
          body(k);
      }
      add16(y + r, scales16(s + g * rows + r),
            combine<late>(z[0], z[1], z[2], z[3]));
    }
  }
}
