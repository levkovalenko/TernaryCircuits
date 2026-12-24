#pragma once
#include "fast.hpp"
// GGML Q8_0. One half scale and 32 signed integer activations.
struct Q8 {
  uint16_t d;
  int8_t qs[32];
};
static_assert(sizeof(Q8) == 34);
struct alignas(64) Plane {
  uint8_t bytes[8][16][4];
};
static_assert(sizeof(Plane) == 512);
// Bit positions 0:1,2:3,4:5,6:7 now identify the four activation blocks.
inline void pack(Plane *out, const uint8_t *ref) {
  for (int i = 0; i < G * N / 16; i++)
    for (int k = 0; k < 8; k++)
      for (int r = 0; r < 16; r++)
        for (int j = 0; j < 4; j++) {
          int code = 0;
          for (int h = 0; h < 4; h++)
            code |= (int8_t(ref[(i * 16 + r) * 128 + 32 * h + 4 * k + j]) + 1)
                    << (2 * h);
          out[i].bytes[k][r][j] = code;
        }
}
template <bool late, bool direct, int pf, bool fused = true>
void eval_planes(const Plane *__restrict w, const uint16_t *__restrict scales,
                 const Q8 *__restrict x, float *__restrict y, int rows = N,
                 int groups = G) {
  fill_n(y, rows, 0.f);
  for (int g = 0; g < groups; g++) {
    auto a = x + 4 * g;
    __m512i bias[4], b[8][4];
    __m512 mul[4];
    for (int h = 0; h < 4; h++) {
      int factor = late ? (1 << (2 * h)) : 1;
      int sum = accumulate(a[h].qs, a[h].qs + 32, 0);
      bias[h] = _mm512_set1_epi32(-sum * factor);
      mul[h] = _mm512_set1_ps(_cvtsh_ss(a[h].d) / factor);
      if constexpr (!direct)
        for (int k = 0; k < 8; k++)
          b[k][h] = _mm512_broadcastd_epi32(_mm_loadu_si32(a[h].qs + 4 * k));
    }
    for (int r = 0; r < rows; r += 16) {
      auto p = w + (g * rows + r) / 16;
      if constexpr (pf > 0) {
        if (r + pf * 16 < rows)
          for (int j = 0; j < 8; j++)
            _mm_prefetch(&p[pf].bytes[j], _MM_HINT_T0);
      }
      __m512i z[4] = {bias[0], bias[1], bias[2], bias[3]};
#pragma GCC unroll 8
      for (int k = 0; k < 8; k++) {
        auto v = _mm512_load_si512(p->bytes[k]);
        auto apply = [&]<int h>() {
          auto act =
              direct ? _mm512_broadcastd_epi32(_mm_loadu_si32(a[h].qs + 4 * k))
                     : b[k][h];
          z[h] = _mm512_dpbusd_epi32(z[h], extract<h, late>(v), act);
        };
        apply.template operator()<0>();
        apply.template operator()<1>();
        apply.template operator()<2>();
        apply.template operator()<3>();
      }
      auto dot = _mm512_mul_ps(_mm512_cvtepi32_ps(z[0]), mul[0]);
#pragma GCC unroll 3
      for (int h = 1; h < 4; h++)
        dot = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]), mul[h], dot);
      auto scale = scales16(scales + g * rows + r);
      auto prev = _mm512_loadu_ps(y + r);
      auto result = fused ? _mm512_fmadd_ps(dot, scale, prev)
                          : _mm512_add_ps(_mm512_mul_ps(dot, scale), prev);
      _mm512_storeu_ps(y + r, result);
    }
  }
}
