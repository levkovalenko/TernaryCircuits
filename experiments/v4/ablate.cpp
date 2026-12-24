#include "graph.hpp"
// Isolate shifts and gate/up fusion on the same activations in one thread.
template <bool late> void direct(const Matrix &m, const float *x, float *y) {
  Q8 q[M / 32];
  ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, q, m.cols);
  eval_planes<late, true, 0>(m.planes.data(), m.scales.data(), q, y, m.rows,
                             m.cols / 128);
}
int main() {
  ggml_cpu_init();
  Model m;
  Matrix a(M, D), b(M, D);
  for (int g = 0; g < G; g++) {
    for (int j : {0, 1}) {
      auto &dst = j ? b : a;
      copy_n(&m.pair.planes[(g * N + j * M) / 16], M / 16,
             &dst.planes[g * M / 16]);
      copy_n(&m.pair.scales[g * N + j * M], M, &dst.scales[g * M]);
    }
  }
  auto input = ggml_new_tensor_1d(m.ctx, GGML_TYPE_F32, M);
  auto stock = ggml_mul_mat(m.ctx, m.wt[2], input);
  auto fast = project(m.ctx, m.down, input);
  ggml_cgraph *graphs[] = {ggml_new_graph(m.ctx), ggml_new_graph(m.ctx)};
  ggml_cplan plans[2];
  vector<uint8_t> work[2];
  for (int j : {0, 1}) {
    ggml_build_forward_expand(graphs[j], j ? fast : stock);
    plans[j] = ggml_graph_plan(graphs[j], 1, nullptr);
    work[j].resize(plans[j].work_size);
    plans[j].work_data = work[j].data();
  }
  mt19937 gen(73119);
  normal_distribution<float> normal;
  auto x = (float *)input->data;
  alignas(64) float y[2][N];
  cout << "scope,round,first,baseline_ms,v4_ms,l2\n";
  for (int test : {0, 1, 2}) {
    bool first = false;
    for (int i = -4; i < 90; i++) {
      for (int j = 0; j < M; j++)
        x[j] = normal(gen);
      first = i % 2 == 0 ? bool(gen() % 2) : !first;
      double times[2];
      for (int j : {int(first), int(!first)}) {
        auto ts = chrono::steady_clock::now();
        if (test == 2) {
          if (ggml_graph_compute(graphs[j], &plans[j]) != GGML_STATUS_SUCCESS)
            abort();
        } else if (j)
          direct<true>(m.pair, x, y[j]);
        else if (test == 0)
          direct<false>(m.pair, x, y[j]);
        else {
          direct<true>(a, x, y[j]);
          direct<true>(b, x, y[j] + M);
        }
        times[j] =
            chrono::duration<double, milli>(chrono::steady_clock::now() - ts)
                .count();
      }
      if (test != 2 && memcmp(y[0], y[1], sizeof(y[0])))
        throw runtime_error("ablation mismatch");
      double e = test == 2 ? relative(stock, fast) : 0;
      if (e > 2e-6)
        throw runtime_error("down error");
      if (i >= 0)
        cout << (test == 0   ? "shift"
                 : test == 1 ? "fusion"
                             : "down")
             << "," << i << "," << first << "," << times[0] << "," << times[1]
             << "," << e << "\n";
    }
  }
}
