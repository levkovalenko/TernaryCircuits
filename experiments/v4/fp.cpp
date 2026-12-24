#include "planes.hpp"
#include <functional>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
int main(int argc, char **argv) {
  ggml_cpu_init();
  Data dat;
  auto ctx = ggml_init({32 << 20, nullptr, false});
  auto wc = ggml_init({1 << 20, nullptr, true});
  auto rep = ggml_backend_cpu_repack_buffer_type();
  auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
  auto gf = ggml_new_graph(ctx);
  ggml_tensor *w[2], *y[2];
  for (int j : {0, 1})
    w[j] = ggml_new_tensor_2d(wc, GGML_TYPE_PQ2_0, D, M);
  auto buf = ggml_backend_alloc_ctx_tensors_from_buft(wc, rep);
  for (int j : {0, 1}) {
    if (!w[j]->extra)
      throw runtime_error("no repack");
    ifstream f(j ? "up.bin" : "gate.bin", ios::binary);
    vector<uint8_t> in(ggml_row_size(GGML_TYPE_PTQ1_0, D) * M),
        pq(ggml_nbytes(w[j]));
    if (!f.read((char *)in.data(), in.size()))
      throw runtime_error("input");
    auto src = ggml_get_type_traits(GGML_TYPE_PTQ1_0),
         dst = ggml_get_type_traits(GGML_TYPE_PQ2_0);
    vector<float> a(D), b(D);
    for (int r = 0; r < M; r++) {
      src->to_float(in.data() + r * in.size() / M, a.data(), D);
      auto p = pq.data() + r * pq.size() / M;
      dst->from_float_ref(a.data(), p, D);
      dst->to_float(p, b.data(), D);
      if (a != b)
        throw runtime_error("different weights");
    }
    ggml_backend_tensor_set(w[j], pq.data(), 0, pq.size());
    y[j] = ggml_mul_mat(ctx, w[j], x);
    ggml_build_forward_expand(gf, y[j]);
  }
  auto plan = ggml_graph_plan(gf, 1, nullptr);
  vector<uint8_t> work(plan.work_size);
  plan.work_data = work.data();
  cerr << ggml_backend_buft_name(rep) << " work_size " << work.size()
       << " nthreads " << plan.n_threads << endl;
  vector<Plane> planes(G * N / 16);
  auto ref = read_data<uint8_t>("ref", G * N * K);
  pack(planes.data(), ref.data());
  Q8 blocks[D / 32];
  auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
  auto input = (float *)x->data;
  alignas(64) float out[N];
  vector<pair<string, function<void()>>> ops;
  ops.emplace_back("prism", [&] {
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS)
      abort();
  });
#define OP(l, b, p)                                                            \
  ops.emplace_back("q8_" #l "_" #b "_" #p, [&] {                               \
    quant(input, blocks, D);                                                   \
    eval_planes<l, b, p>(planes.data(), dat.scales.data(), blocks, out);       \
  });
  OP(0, 0, 0);
  OP(1, 0, 0);
  OP(1, 1, 0);
  OP(1, 0, 2);
  OP(1, 0, 5);
  OP(1, 1, 5);
  int rounds = argc > 1 ? atoi(argv[1]) : 23;
  mt19937 gen(4281);
  normal_distribution<float> normal;
  vector<float> oracle(N);
  cout << "round,method,ms,rel_l2,max_abs\n";
  for (int i = -4; i < rounds; i++) {
    for (int j = 0; j < D; j++)
      input[j] = i == -4   ? 0
                 : i == -3 ? 1
                 : i == -2 ? -8
                 : i == -1 ? (j % 2 ? 127.f : -127.f)
                           : ldexpf(normal(gen), (j / 32) % 6 - 3);
    shuffle(ops.begin(), ops.end(), gen);
    bool first = true;
    vector<pair<string, double>> results;
    for (auto &[name, f] : ops) {
      auto a = chrono::steady_clock::now();
      f();
      double t =
          chrono::duration<double, milli>(chrono::steady_clock::now() - a)
              .count();
      if (name != "prism") {
        if (first)
          memcpy(oracle.data(), out, sizeof(out));
        else if (memcmp(out, oracle.data(), sizeof(out)))
          throw runtime_error(name);
        first = false;
      }
      results.emplace_back(name, t);
    }
    double err = 0, base = 0, largest = 0;
    for (int k = 0; k < N; k++) {
      double z = ((float *)y[k / M]->data)[k % M], e = z - oracle[k];
      err += e * e;
      base += z * z;
      largest = max(largest, fabs(e));
    }
    double rel = sqrt(err / max(base, 1e-40));
    if (!(rel < 2e-6))
      throw runtime_error("Prism mismatch " + to_string(rel));
    if (i >= 0)
      for (auto &[name, t] : results)
        cout << i << "," << name << "," << t << "," << rel << "," << largest
             << "\n";
  }
  ggml_backend_buffer_free(buf);
  ggml_free(wc);
  ggml_free(ctx);
}
