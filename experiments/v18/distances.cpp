#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// A signed ternary vector is determined by its support and its positive mask.
// A mismatch in support always counts, even if both positive bits are zero.
extern "C" void lower(int m, const uint32_t * s, const uint32_t * p, int32_t * out) {
    for(int i=0;i<m;++i) {
        const uint32_t a=s[i], b=p[i], c=b^a;
        int best=std::max(0,__builtin_popcount(a)-1);
        #pragma omp simd reduction(min:best)
        for(int j=0;j<m;++j) {
            uint32_t mask = a^s[j];
            int x = __builtin_popcount(mask | (b^p[j]));
            int y = __builtin_popcount(mask | (c^p[j]));
            best = std::min(best, i == j ? 33 : std::min(x,y));
        }
        out[i]=best;
    }
}
