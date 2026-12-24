// Feasible segment prices. Each nonzero target segment must be paid for
// by one matching projection or at least two half-price projections.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cstdlib>

namespace {
constexpr int unit = 840, max_segments = 24, stride = 3281;
using Prices = std::array<int, max_segments>;
struct Atom {
    int size = 0, hits = 0;
    Prices index{};
};
}
extern "C" int64_t terms(int segments, int gates, int rows, const int32_t *codes,
                         const int32_t *support, const int32_t *target, int32_t *out) {
    if (segments < 1 || segments > max_segments) return -1;
    std::vector<std::vector<int>> by_code(segments*stride);
    std::vector<Atom> atoms;
    Prices initial;
    initial.fill(unit);
    for (int i = 0; i < gates; ++i) {
        Atom a;
        for (int j = 0; j < segments; ++j)
            if (support[i] & (1<<j)) a.index[a.size++] = j;
        if (a.size <= 1) continue;
        for (int k = 0; k < a.size; ++k) {
            int j = a.index[k], x = std::abs(codes[i*segments+j]);
            // One hit is possible for any pair. Larger atoms start with zero hits.
            initial[j] = std::min(initial[j], 2*unit/std::max(3,a.size));
            if (x && x < stride) by_code[j*stride+x].push_back(atoms.size());
        }
        atoms.push_back(a);
    }
    int64_t total = 0;
    std::vector<int> seen;
    for (int r = 0; r < rows; ++r) {
        Prices p = initial;
        for (int j = 0; j < segments; ++j) {
            int x = std::abs(target[r*segments+j]);
            if (x >= stride) return -2;
            if (!x) p[j] = 0;
            else for (int i : by_code[j*stride+x])
                if (++atoms[i].hits == 1) seen.push_back(i);
        }
        for (int id : seen) {
            Atom &a = atoms[id];
            if (a.size+a.hits>3) {
                int cap = 2*unit/(a.size+a.hits);
                for (int k = 0; k < a.size; ++k) {
                    int j = a.index[k];
                    p[j] = std::min(p[j],cap);
                }
            }
            a.hits = 0;
        }
        seen.clear();
        int sum = 0;
        for (int j=0; j<segments; ++j) sum += p[j];
        out[r] = (sum+unit-1)/unit;
        total += out[r];
    }
    return total;
}
