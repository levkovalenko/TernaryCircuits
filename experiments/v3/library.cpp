#include "kernels.hpp"
#include <span>
extern "C" const uint8_t selectors[G * N * 26];
extern "C" const uint16_t scale16[G * N];
struct Weights {
  span<const uint8_t> s5t{selectors};
  span<const uint16_t> scales{scale16};
};
extern "C" __attribute__((visibility("default"))) int
bonsai_gate_up(const int8_t *input, int batch, float *output) {
  if (!input || !output || (batch != 1 && batch != B))
    return -1;
  const Weights w{};
  try {
    if (batch == 1)
      run_split5(w, input, output, N);
    else
      sparse<5, true>(w, input, output, N);
    return 0;
  } catch (const bad_alloc &) {
    return -2;
  }
}

// Optional expansion for sustained batch-32 evaluation. Shared across threads.
struct FastWeights {
  vector<uint8_t> s4 = vector<uint8_t>(G * N * 32);
  span<const uint16_t> scales{scale16};
  FastWeights() {
    for (int i = 0; i < G * N; i++) {
      const auto base = selectors + (i / 32) * (32 * 26) + (i % 32);
      unsigned buf = 0, mult = 1;
      int dest = 0;
      for (int j = 0; j < 26; j++) {
        buf += unsigned(base[j * 32]) * mult;
        mult *= (j == 25 ? 27 : 243);
        while (mult >= 81) {
          if (dest >= 32)
            throw runtime_error("selector width");
          s4[32 * i + dest++] = buf % 81;
          buf /= 81;
          mult /= 81;
        }
      }
      if (dest != 32 || buf || mult != 1)
        throw runtime_error("invalid factor");
    }
  }
};
extern "C" __attribute__((visibility("default"))) int
bonsai_gate_up_fast(const int8_t *input, int batch, float *output) {
  if (!input || !output || batch != B)
    return -1;
  try {
    static const FastWeights w{};
    sparse<4, false>(w, input, output, N);
    return 0;
  } catch (const bad_alloc &) {
    return -2;
  } catch (...) {
    return -3;
  }
}
