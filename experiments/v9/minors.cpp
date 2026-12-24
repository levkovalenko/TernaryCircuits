// Exact minors sharing the first n-1 rows, via fraction-free elimination.
#include <cstdint>
#include <gmpxx.h>
#include <vector>
#include <string>
#include <cstring>

extern "C" int minors(int n, int rows, const int8_t* w, char* result, int capacity) {
    if (n < 2 || n > 128 || rows < n || rows > 256 || capacity <= 0) return -1;
    std::vector<mpz_class> a(rows*n);
    for (int i = 0; i < rows*n; ++i) a[i] = w[i];
    // Only the first n-1 rows are pivot candidates. Do not mix the separate
    // last rows. A common dependent prefix makes all the minors zero.
    int sign = 1;
    mpz_class prev = 1;
    auto at = [&](int i, int j) { return a[i*n+j].get_mpz_t(); };
    for (int k = 0; k < n-1; ++k) {
        if (a[k*n+k] == 0) {
            int p = k+1;
            while (p < n-1 && a[p*n+k] == 0) ++p;
            if (p == n-1) {
                // A zero pivot in a fixed column does not imply dependence.
                // Exchange columns within the prefix if the prefix has full rank.
                int q = k+1;
                for (; q<n; ++q) {
                    p = k;
                    while (p < n-1 && a[p*n+q] == 0) ++p;
                    if (p < n-1) break;
                }
                if (q == n) {
                    if (capacity < 2) return -2;
                    std::strcpy(result, "0");
                    return 0;
                }
                for (int i=0; i<rows; ++i) mpz_swap(at(i,k),at(i,q));
                sign = -sign;
            }
            if (p != k) {
                for (int j=k; j<n; ++j) mpz_swap(at(k,j),at(p,j));
                sign = -sign;
            }
        }
        for (int i=k+1; i<rows; ++i)
            for (int j=k+1; j<n; ++j) {
                auto z = at(i,j);
                mpz_mul(z, z, at(k,k));
                mpz_submul(z, at(i,k), at(k,j));
                if (k) mpz_divexact(z, z, prev.get_mpz_t());
            }
        prev = a[k*n+k];
    }
    std::string text;
    for (int i=n-1; i<rows; ++i) {
        if (!text.empty()) text += " ";
        mpz_class value = sign*a[i*n+n-1];
        text += value.get_str();
    }
    if (text.size() >= static_cast<size_t>(capacity)) return -2;
    std::strcpy(result, text.c_str());
    return 1;
}

// Exact integer Gram matrix. At most 40,000 ternary products per entry.
extern "C" int gram(int n, int rows, const int8_t* w, int32_t* g) {
    if (n < 1 || n > 128 || rows < 1 || rows > 40000) return -1;
    for (int i = 0; i < n*n; ++i) g[i] = 0;
    for (int k = 0; k < rows; ++k) {
        auto row = w + k*n;
        for (int i = 0; i < n; ++i) {
            int c = row[i];
            if (c)
                for (int j = 0; j < n; ++j)
                    g[i*n+j] += c*row[j];
        }
    }
    return 0;
}
