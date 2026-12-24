#define GROUP_ONLY
#include "bench.cpp"
extern "C" void gate32(const int16_t *, int16_t *, int16_t *);
constexpr int B = 32;
struct Batch {
  alignas(64) int8_t x[B][K];
  alignas(64) int16_t transposed[K][B];
  alignas(64) int16_t rowout[B][M];
  alignas(64) int16_t colout[M][B];
  alignas(64) int16_t scratch[53000 * B];
};
#ifndef FULL
static void native32(const Data &, Batch &b) {
  gate32(&b.transposed[0][0], &b.colout[0][0], b.scratch);
}
#endif
template <int Tile> static void tiled(const Data &d, Batch &b, int g) {
  const auto p = d.q2.data() + g * M * 32;
  const auto mask = _mm512_set1_epi8(3);
  for (int t = 0; t < B; t += Tile) {
    int correction[Tile];
    for (int j = 0; j < Tile; j++)
      correction[j] = -accumulate(b.x[t + j], b.x[t + j] + K, 0);
    for (int r = 0; r < M; r += 16) {
      __m512i acc[Tile];
#pragma GCC unroll 16
      for (int j = 0; j < Tile; j++)
        acc[j] = _mm512_set1_epi32(correction[j]);
      for (int k = 0; k < 8; k++) {
        auto v = _mm512_loadu_si512(p + r * 32 + 64 * k);
#pragma GCC unroll 4
        for (int h = 0; h < 4; h++) {
          auto w = _mm512_srli_epi16(v, 2 * h) & mask;
#pragma GCC unroll 16
          for (int j = 0; j < Tile; j++) {
            auto a = _mm512_broadcastd_epi32(
                _mm_loadu_si32(b.x[t + j] + 16 * k + 4 * h));
            acc[j] = _mm512_dpbusd_epi32(acc[j], w, a);
          }
        }
      }
#pragma GCC unroll 16
      for (int j = 0; j < Tile; j++)
        _mm256_storeu_si256((__m256i *)(b.rowout[t + j] + r),
                            _mm512_cvtepi32_epi16(acc[j]));
    }
  }
}
#ifndef FULL
int main() {
  Data d;
  static Batch b;
  mt19937 gen(440);
  vector<pair<string, void (*)(const Data &, Batch &)>> tests = {
      {"q2x8", [](const Data &d, Batch &b) { tiled<8>(d, b, 0); }},
      {"q2x16", [](const Data &d, Batch &b) { tiled<16>(d, b, 0); }},
      {"native32", native32}};
  vector<int32_t> expected(B * M);
  cout << "round,method,microseconds,checksum\n";
  for (int i = -10; i < 51; i++) {
    for (int j = 0; j < B; j++) {
      for (int k = 0; k < K; k++) {
        auto v = i < -6    ? int(k == B * (i + 10) + j)
                 : i == -6 ? -128
                 : i == -5 ? 127
                           : int(gen() % 256) - 128;
        b.transposed[k][j] = b.x[j][k] = v;
      }
      if (i < 0)
        ref(d, 0, b.x[j], expected.data() + M * j);
      else
        dot<true>(d, 0, b.x[j], expected.data() + M * j);
    }
    shuffle(tests.begin(), tests.end(), gen);
    for (auto &[name, op] : tests) {
      op(d, b);
      int reps = 4;
      auto begin = chrono::steady_clock::now();
      for (int rep = 0; rep < reps; rep++) {
        op(d, b);
        asm volatile("" ::: "memory");
      }
      auto end = chrono::steady_clock::now();
      long sum = 0;
      bool col = op == native32;
      for (int j = 0; j < B; j++)
        for (int r = 0; r < M; r++) {
          auto val = col ? b.colout[r][j] : b.rowout[j][r];
          if (val != expected[j * M + r])
            throw runtime_error("incorrect batch: " + name);
          sum += val;
        }
      if (i >= 0)
        printf("%d,%s,%.3f,%ld\n", i, name.c_str(),
               chrono::duration<double, micro>(end - begin).count() / reps,
               sum);
    }
  }
}
#endif
