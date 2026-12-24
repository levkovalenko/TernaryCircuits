// Greedy selection of reusable pairs, normalized up to simultaneous sign
// reversal. Input: m x p signed graph references. Each packed occurrence keeps
// its row and columns.
#include <algorithm>
#include <cstdint>
#include <vector>

using U = uint64_t;
struct Run {
  int start, end;
};

extern "C" int match_pairs(int32_t *a, int m, int p, int next, int32_t *ops) {
  // ID: 18 bits each, relative sign: 1 bit, row: 16 bits, column: 5 bits twice.
  if (p > 32 || m >= (1 << 16) || next >= (1 << 18))
    return -1;
  std::vector<U> occ;
  occ.reserve(size_t(m) * p * (p - 1) / 2);
  for (int r = 0; r < m; ++r) {
    const int *row = a + r * p;
    for (int i = 0; i < p; ++i)
      if (row[i])
        for (int j = i + 1; j < p; ++j)
          if (row[j]) {
            U key = (U(std::abs(row[i])) << 19) | (U(std::abs(row[j])) << 1) |
                    ((row[i] < 0) != (row[j] < 0));
            occ.push_back((key << 26) | (U(r) << 10) | (i << 5) | j);
          }
  }
  std::sort(occ.begin(), occ.end());
  std::vector<std::vector<Run>> runs(3);
  for (int i = 0, j; i < int(occ.size()); i = j) {
    j = i + 1;
    while (j < int(occ.size()) && (occ[i] >> 26) == (occ[j] >> 26))
      ++j;
    if (j - i < 2)
      continue;
    if (j - i >= int(runs.size()))
      runs.resize(j - i + 1);
    runs[j - i].push_back({i, j});
  }
  int created = 0;
  for (int freq = int(runs.size()) - 1; freq >= 2; --freq) {
    for (auto run : runs[freq]) {
      auto alive = [&](U x) {
        int *row = a + ((x >> 10) & 0xffff) * p;
        int u = std::abs(row[(x >> 5) & 31]), v = std::abs(row[x & 31]);
        return u && v && u < next && v < next;
      };
      // Defer a partially used pair until its current frequency is reached.
      int available = 0;
      for (int h = run.start; h < run.end; ++h)
        available += alive(occ[h]);
      if (available < 2)
        continue;
      if (available < freq) {
        runs[available].push_back(run);
        continue;
      }
      U key = occ[run.start] >> 26;
      ops[2 * created] = int(key >> 19);
      ops[2 * created + 1] = int((key >> 1) & 262143) * ((key & 1) ? -1 : 1);
      for (int h = run.start; h < run.end; ++h)
        if (alive(occ[h])) {
          U x = occ[h];
          int *row = a + ((x >> 10) & 0xffff) * p;
          int &u = row[(x >> 5) & 31];
          u = (u < 0 ? -1 : 1) * (next + created);
          row[x & 31] = 0;
        }
      ++created;
    }
  }
  return created;
}
