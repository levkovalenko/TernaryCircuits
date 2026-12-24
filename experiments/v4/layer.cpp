#include "graph.hpp"
int main(int argc, char **argv) {
  ggml_cpu_init();
  Model m;
  int runs = argc > 1 ? atoi(argv[1]) : 60;
  unsigned seed = argc > 2 ? atoi(argv[2]) : 9017;
  cout << "scope,seed,round,first,prism_ms,v4_ms,gate_l2,up_l2,out_l2,changed_"
          "q8_bytes\n";
  for (bool full : {false, true}) {
    Graph ref(m, false, full), opt(m, true, full);
    mt19937 gen(seed);
    normal_distribution<float> normal;
    bool reverse = false;
    for (int i = -6; i < runs; i++) {
      for (int j = 0; j < D; j++)
        ((float *)m.input->data)[j] = i == -6   ? 0
                                      : i == -5 ? 1
                                      : i == -4 ? -1
                                      : i == -3 ? (j % 2 ? 127.f : -127.f)
                                                : normal(gen);
      if (i % 2 == 0)
        reverse = gen() % 2;
      else
        reverse = !reverse;
      double times[2];
      for (int id : {int(reverse), int(!reverse)}) {
        auto start = chrono::steady_clock::now();
        (id ? opt : ref).compute();
        times[id] =
            chrono::duration<double, milli>(chrono::steady_clock::now() - start)
                .count();
      }
      double gate = relative(ref.gate, opt.gate), up = relative(ref.up, opt.up),
             out = full ? relative(ref.out, opt.out) : 0;
      if (max(gate, up) > 2e-6 || out > 0.01)
        throw runtime_error("precision " + to_string(gate) + " " +
                            to_string(up) + " " + to_string(out));
      int changed = 0;
      if (full) {
        uint8_t a[M / 32 * 34], b[sizeof(a)];
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        quant((float *)ref.hidden->data, a, M);
        quant((float *)opt.hidden->data, b, M);
        for (size_t j = 0; j < sizeof(a); j++)
          changed += a[j] != b[j];
      }
      if (i >= 0)
        cout << (full ? "ffn" : "pair") << "," << seed << "," << i << ","
             << (reverse ? "v4" : "prism") << "," << times[0] << "," << times[1]
             << "," << gate << "," << up << "," << out << "," << changed
             << "\n";
    }
  }
}
