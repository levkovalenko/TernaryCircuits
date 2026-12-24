#define FULL
#include "batch.cpp"
#include "compiled/symbols.h"

static Batch tmp;
static void static1(const Data &, int g, const int8_t *x, int32_t *y) {
  alignas(64) int32_t v[K];
  static int32_t scratch[53000];
  for (int k = 0; k < K; k++)
    v[k] = x[k];
  s_ops[g](v, y, scratch);
}
template <int Tile>
static void projection(const Data &d, const int8_t *x, float *y) {
  // Identical external layout [batch, coordinate] for both input and output.
  static float accum[M][B];
  if constexpr (Tile == 0)
    for (auto &row : accum)
      fill_n(row, B, 0.f);
  else
    fill_n(y, M * B, 0.f);
  for (int g = 0; g < G; g++) {
    const auto scale = d.scale.data() + M * g;
    if constexpr (Tile == 0) {
      for (int j = 0; j < B; j++)
        for (int k = 0; k < K; k++)
          tmp.transposed[k][j] = x[(j * G + g) * K + k];
      v_ops[g](&tmp.transposed[0][0], &tmp.colout[0][0], tmp.scratch);
      for (int r = 0; r < M; r++)
        for (int j = 0; j < B; j++)
          accum[r][j] += scale[r] * tmp.colout[r][j];
    } else {
      for (int j = 0; j < B; j++)
        copy_n(x + (j * G + g) * K, K, tmp.x[j]);
      tiled<Tile>(d, tmp, g);
      for (int j = 0; j < B; j++)
        for (int r = 0; r < M; r++)
          y[j * M + r] += scale[r] * tmp.rowout[j][r];
    }
  }
  if constexpr (Tile == 0) {
    for (int r = 0; r < M; r += 32)
      for (int j = 0; j < B; j++)
        for (int k = r; k < r + 32; k++)
          y[j * M + k] = accum[k][j];
  }
}
static void check(const Data &d) {
  vector<int32_t> expected(M), got(M);
  vector<int8_t> x(K);
  for (int g = 0; g < G; g++) {
    for (int k = 0; k < K; k++) {
      fill(x.begin(), x.end(), 0);
      x[k] = 1;
      static1(d, g, x.data(), got.data());
      for (int r = 0; r < M; r++)
        if (got[r] != d.ref[(g * M + r) * K + k])
          throw runtime_error("scalar basis");
      if (k % 32 == 0) {
        for (int i = 0; i < K; i++)
          for (int j = 0; j < 32; j++)
            tmp.transposed[i][j] = (i == k + j);
        v_ops[g](&tmp.transposed[0][0], &tmp.colout[0][0], tmp.scratch);
        for (int r = 0; r < M; r++)
          for (int j = 0; j < B; j++)
            if (tmp.colout[r][j] != d.ref[(g * M + r) * K + k + j])
              throw runtime_error("batch basis");
      }
    }
  }
  cerr << "Both generated executables reproduce 89128960 basis coefficients.\n";
}
using Projection = void (*)(const Data &, const int8_t *, float *);
template <Op op> void single(const Data &d, const int8_t *x, float *y) {
  run(d, op, x, y);
}
int main() {
  Data d;
  check(d);
  mt19937 gen(2026);
  vector<int8_t> x(B * G * K);
  vector<float> expected(B * M), y(B * M);
  cout << "batch,round,method,microseconds,checksum\n";
  for (int batch : {1, 32}) {
    vector<pair<string, Projection>> tests;
    if (batch == 1)
      tests = {{"q2", single<dot<true>>},
               {"native", single<static1>},
               {"lut3", single<lut3>}};
    else
      tests = {{"q2x8", projection<8>},
               {"q2x16", projection<16>},
               {"native32", projection<0>}};
    for (int i = -4; i < 51; i++) {
      for (auto &v : x)
        v = i == -4 ? -128 : i == -3 ? 127 : int(gen() % 256) - 128;
      if (i < 0)
        for (int j = 0; j < batch; j++)
          run(d, ref, x.data() + j * G * K, expected.data() + j * M);
      shuffle(tests.begin(), tests.end(), gen);
      bool first = i >= 0;
      for (auto &[name, op] : tests) {
        auto begin = chrono::steady_clock::now();
        op(d, x.data(), y.data());
        auto end = chrono::steady_clock::now();
        if (first) {
          copy_n(y.begin(), batch * M, expected.begin());
          first = false;
        } else if (!equal(y.begin(), y.begin() + batch * M, expected.begin()))
          throw runtime_error(name);
        auto us = chrono::duration<double, micro>(end - begin).count();
        if (i >= 0)
          printf("%d,%d,%s,%.3f,%.12g\n", batch, i, name.c_str(), us,
                 accumulate(y.begin(), y.begin() + batch * M, 0.));
      }
    }
  }
}
