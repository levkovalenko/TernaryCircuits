// Device-independent search over signed ternary coefficients. No target code
// emitted.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
using U = uint16_t;
inline U flip(U a) { return U((a << 8) | (a >> 8)); }
inline int cap(U a) { return a ? int(bit_ceil((unsigned)popcount(a))) : 0; }
struct Edge {
  int r, i, j, k, s, t;
};
struct Opt {
  int row, slot, prev;
};
struct Solver {
  int rows, n, budget;
  vector<U> val;
  vector<int> room;
  vector<unsigned> mask;
  vector<vector<int>> peers;
  vector<Edge> picked;
  int freecell(int r, int i) { return !(mask[r] >> i & 1); }
  U get(int r, int i) { return val[r * n + i]; }
  int cost(int r, int i, int j) {
    return 2 * max(cap(get(r, i)), cap(get(r, j)));
  }
  void take(int r, int i, int j) {
    room[r] -= cost(r, i, j) - cap(get(r, i)) - cap(get(r, j));
    mask[r] |= (1u << i) | (1u << j);
  }
  // One edge consumes three recipient slots. A donor pair can have many
  // readers, but neither endpoint can participate in a different pair.
  vector<int> mate;
  bool available(int row, int i, int j, bool allow_reads) {
    if (allow_reads && mate[row * n + i] == j)
      return true;
    return freecell(row, i) && freecell(row, j) &&
           room[row] >= cost(row, i, j) - cap(get(row, i)) - cap(get(row, j));
  }
  void reserve(int row, int i, int j) {
    if (mate[row * n + i] == j)
      return;
    take(row, i, j);
    mate[row * n + i] = j;
    mate[row * n + j] = i;
  }
  void select(const Edge &e, bool allow_reads) {
    auto [r, i, j, k, s, t] = e;
    if (!freecell(r, i) || !freecell(r, j) || !freecell(r, k) ||
        !available(s, i, j, allow_reads) || !available(t, k, j, allow_reads))
      return;
    int charge = cost(s, i, j) + cost(t, k, j) - cap(get(r, i)) -
                 cap(get(r, j)) - cap(get(r, k));
    if (room[r] < charge)
      return;
    reserve(s, i, j);
    reserve(t, k, j);
    room[r] -= charge;
    mask[r] |= (1u << i) | (1u << j) | (1u << k);
    picked.push_back(e);
  }
  int run(bool early) {
    mate.assign(rows * n, -1);
    array<int, 65536> head{};
    vector<Opt> list;
    vector<vector<Edge>> bucket(100);
    // For each middle term b, find all oriented u and v with u+v=b.
    for (int r = 0; r < rows; r++) {
      for (int j = 0; j < n; j++) {
        U b = get(r, j);
        if (!b || !freecell(r, j))
          continue;
        list.clear();
        for (int i = 0; i < n; i++)
          if (i != j && freecell(r, i)) {
            for (int signed_s : peers[r * n + i]) {
              int s = abs(signed_s) - 1;
              U u = get(s, j);
              if (signed_s < 0)
                u = flip(u);
              if (!u || u == b || (b & flip(u)) || !freecell(s, j))
                continue;
              U mismatch = b ^ u;
              U v = (mismatch & b) | flip(mismatch & u);
              for (int z = head[v]; z; z = list[z - 1].prev) {
                auto [t, k, prev] = list[z - 1];
                if (i == k || s == t)
                  continue;
                int pr = cost(s, i, j) + cost(t, k, j) - cap(get(r, i)) -
                         cap(b) - cap(get(r, k));
                int ps = cost(s, i, j) - cap(get(s, i)) - cap(get(s, j));
                int pt = cost(t, k, j) - cap(get(t, k)) - cap(get(t, j));
                if (pr > room[r] || ps > room[s] || pt > room[t])
                  continue;
                int score = pr + ps + pt;
                bucket.at(clamp(score, 0, 99)).push_back({r, i, j, k, s, t});
              }
              list.push_back({s, i, head[u]});
              head[u] = list.size();
            }
          }
        for (auto opt : list) {
          U u = get(opt.row, j);
          head[u] = 0;
          head[flip(u)] = 0;
        }
      }
    }
    if (!early) {
      for (const auto &b : bucket)
        for (const auto &e : b)
          select(e, false);
    }
    int prefix = static_cast<int>(picked.size());
    for (const auto &b : bucket)
      for (const auto &e : b)
        select(e, true);
    return prefix;
  }
};
extern "C" int extend(int rows, int n, const U *codes, const int32_t *pre,
                      int num, int32_t *out, int capacity, int32_t *prefix, int early) {
  constexpr int budget = 128;
  if (n > 24 || rows > 40000 || n < 3 || rows <= 0)
    return -1;
  Solver a{};
  a.rows = rows;
  a.n = n;
  a.budget = budget;
  a.val.assign(codes, codes + rows * n);
  a.room.assign(rows, budget);
  a.mask.resize(rows);
  a.peers.resize(rows * n);
  for (int r = 0; r < rows; r++)
    for (int j = 0; j < n; j++)
      a.room[r] -= cap(a.get(r, j));
  for (int h = 0; h < num; h++) {
    int r = pre[3*h], i = pre[3*h+1], j = pre[3*h+2];
    if (r < 0 || r >= rows || i < 0 || i >= n || j < 0 || j >= n ||
        i == j || !a.freecell(r, i) || !a.freecell(r, j))
      return -3;
    a.take(r, i, j);
  }
  // Exclude rows already requiring a split from the search. They will be
  // handled separately.
  for (int r = 0; r < rows; r++)
    if (a.room[r] < 0)
      a.mask[r] = ~0u;
  vector<vector<int>> groups(65536);
  for (int i = 0; i < n; i++) {
    for (int r = 0; r < rows; r++) {
      U u = a.get(r, i);
      if (!u || !a.freecell(r, i))
        continue;
      groups[min(u, flip(u))].push_back(r);
    }
    for (auto &g : groups) {
      if (g.size() > 256)
        return -2;
      for (int r : g)
        for (int s : g)
          if (r != s)
            a.peers[r * n + i].push_back(a.get(r, i) == a.get(s, i) ? s + 1
                                                                    : -s - 1);
      g.clear();
    }
  }
  *prefix = a.run(early != 0);
  if (a.picked.size() > static_cast<size_t>(capacity))
    return -4;
  int k = 0;
  for (auto e : a.picked)
    for (int v : {e.r, e.i, e.j, e.k, e.s, e.t})
      out[k++] = v;
  return static_cast<int>(a.picked.size());
}
