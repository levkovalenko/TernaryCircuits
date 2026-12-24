#pragma once
#include "planes.hpp"
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
using T = ggml_tensor;
template <class A> void load(const string &file, A *data, size_t count) {
  ifstream f(file, ios::binary);
  if (!f.read((char *)data, sizeof(A) * count) || f.peek() != EOF)
    throw runtime_error(file);
}
struct Matrix {
  int rows, cols;
  vector<Plane> planes;
  vector<uint16_t> scales;
  Matrix(int m, int n)
      : rows(m), cols(n), planes(m * n / 2048), scales(m * n / 128) {}
  // Source layout [row, group, {half scale, 32 bytes of 4 codes}].
  void insert(const vector<uint8_t> &pq, int start, int m) {
    if (start % 16 || m % 16 || start + m > rows ||
        pq.size() != size_t(m * cols / 128) * 34)
      throw runtime_error("shape");
    for (int g = 0; g < cols / 128; g++)
      for (int r = 0; r < m; r++) {
        auto p = pq.data() + 34 * (r * (cols / 128) + g);
        int target = g * rows + start + r;
        memcpy(&scales[target], p, 2);
        for (int k = 0; k < 8; k++)
          for (int j = 0; j < 4; j++) {
            unsigned b = 0;
            for (int h = 0; h < 4; h++)
              b |= ((p[2 + 8 * h + k] >> (2 * j)) & 3) << (2 * h);
            planes[target / 16].bytes[k][r % 16][j] = b;
          }
      }
  }
};
void product(T *dst, int ith, int nth, void *userdata) {
  GGML_ASSERT(ith == 0 && nth == 1);
  auto &m = *static_cast<Matrix *>(userdata);
  Q8 q[M / 32];
  auto src = dst->src[0];
  GGML_ASSERT(ggml_is_contiguous(src) && src->ne[0] == m.cols &&
              ggml_nelements(src) == m.cols && src->type == GGML_TYPE_F32);
  ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)
      ->from_float((float *)src->data, q, m.cols);
  eval_planes<true, true, 0>(m.planes.data(), m.scales.data(), q,
                             (float *)dst->data, m.rows, m.cols / 128);
}
T *project(ggml_context *ctx, Matrix &m, T *x) {
  return ggml_custom_4d(ctx, GGML_TYPE_F32, m.rows, 1, 1, 1, &x, 1, product, 1,
                        &m);
}
struct Model {
  ggml_context *ctx = ggml_init({64 << 20, nullptr, false});
  ggml_context *wc = ggml_init({1 << 20, nullptr, true});
  Matrix pair{N, D}, down{D, M};
  T *wt[3], *input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D), *signs[2], *rot;
  ggml_backend_buffer_t buf;
  Model() {
    for (int i : {0, 1, 2})
      wt[i] = ggml_new_tensor_2d(wc, GGML_TYPE_PQ2_0, i == 2 ? M : D,
                                 i == 2 ? D : M);
    buf = ggml_backend_alloc_ctx_tensors_from_buft(
        wc, ggml_backend_cpu_repack_buffer_type());
    for (int i : {0, 1, 2}) {
      T *t = wt[i];
      if (!t->extra)
        throw runtime_error("missing repack");
      int n = t->ne[0], m = t->ne[1];
      size_t sz = ggml_row_size(GGML_TYPE_PTQ1_0, n);
      vector<uint8_t> raw(sz * m), pq(ggml_nbytes(t));
      load(i == 0   ? "gate.bin"
           : i == 1 ? "up.bin"
                    : "down.bin",
           raw.data(), raw.size());
      auto src = ggml_get_type_traits(GGML_TYPE_PTQ1_0),
           dst = ggml_get_type_traits(GGML_TYPE_PQ2_0);
      vector<float> a(n), b(n);
      for (int r = 0; r < m; r++) {
        src->to_float(raw.data() + r * sz, a.data(), n);
        auto p = pq.data() + r * (pq.size() / m);
        dst->from_float_ref(a.data(), p, n);
        dst->to_float(p, b.data(), n);
        if (a != b)
          throw runtime_error("conversion");
      }
      ggml_backend_tensor_set(t, pq.data(), 0, pq.size());
      auto start = chrono::steady_clock::now();
      if (i == 2)
        down.insert(pq, 0, m);
      else
        pair.insert(pq, i * M, m);
      cerr << "pack " << i << " "
           << chrono::duration<double, milli>(chrono::steady_clock::now() -
                                              start)
                  .count()
           << " ms\n";
    }
    vector<float> f(D + M);
    load("signs.bin", f.data(), f.size());
    for (int j : {0, 1}) {
      signs[j] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, j ? M : D);
      memcpy(signs[j]->data, f.data() + j * D, (j ? M : D) * 4);
    }
    rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1024);
    for (int j = 0; j < 1024; j++)
      for (int k = 0; k < 1024; k++)
        ((float *)rot->data)[j * 1024 + k] =
            __builtin_parity(j & k) ? -1.f / 32 : 1.f / 32;
  }
  T *rotate(T *x, int i) {
    auto h = ggml_mul(ctx, x, signs[i]);
    h = ggml_reshape_2d(ctx, h, 1024, x->ne[0] / 1024);
    h = ggml_mul_mat(ctx, rot, h);
    ggml_mul_mat_set_hint(h, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_1d(ctx, h, x->ne[0]);
  }
  ~Model() {
    ggml_backend_buffer_free(buf);
    ggml_free(wc);
    ggml_free(ctx);
  }
};
struct Graph {
  ggml_cgraph *gf;
  ggml_cplan plan;
  vector<uint8_t> work;
  T *gate, *up, *out = nullptr, *hidden = nullptr;
  Graph(Model &m, bool fast, bool full) {
    auto c = m.ctx;
    gf = ggml_new_graph(c);
    auto h = full ? m.rotate(m.input, 0) : m.input;
    if (fast) {
      auto both = project(c, m.pair, h);
      gate = ggml_view_1d(c, both, M, 0);
      up = ggml_view_1d(c, both, M, M * sizeof(float));
    } else {
      gate = ggml_mul_mat(c, m.wt[0], h);
      up = ggml_mul_mat(c, m.wt[1], h);
    }
    if (full) {
      hidden = m.rotate(ggml_swiglu_split(c, gate, up), 1);
      out =
          fast ? project(c, m.down, hidden) : ggml_mul_mat(c, m.wt[2], hidden);
      ggml_build_forward_expand(gf, out);
    } else {
      ggml_build_forward_expand(gf, gate);
      ggml_build_forward_expand(gf, up);
    }
    plan = ggml_graph_plan(gf, 1, nullptr);
    work.resize(plan.work_size);
    plan.work_data = work.data();
  }
  void compute() {
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS)
      throw runtime_error("compute");
  }
};
double relative(T *a, T *b) {
  double err = 0, norm = 0;
  for (int k = 0; k < ggml_nelements(a); k++) {
    double v = ((float *)a->data)[k], e = v - ((float *)b->data)[k];
    err += e * e;
    norm += v * v;
  }
  double value = sqrt(err / max(norm, 1e-40));
  if (!isfinite(value))
    throw runtime_error("nan");
  return value;
}
