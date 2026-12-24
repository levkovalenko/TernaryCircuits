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
  long long candidates = 0, cancels = 0, active = 0, overlap = 0;
  int freecell(int r, int i) { return !(mask[r] >> i & 1); }
  U get(int r, int i) { return val[r * n + i]; }
  int cost(int r, int i, int j) {
    return 2 * max(cap(get(r, i)), cap(get(r, j)));
  }
  void take(int r, int i, int j) {
    room[r] -= cost(r, i, j) - cap(get(r, i)) - cap(get(r, j));
    mask[r] |= (1u << i) | (1u << j);
  }
  void select(const Edge &e, int mode) {
    auto [r, i, j, k, s, t] = e;
    if (!freecell(r, i) || !freecell(r, j) || !freecell(r, k) ||
        !freecell(s, i) || !freecell(s, j) || !freecell(t, j) ||
        !freecell(t, k))
      return;
    if (room[r] < cost(s, i, j) + cost(t, k, j) - cap(get(r, i)) -
                      cap(get(r, j)) - cap(get(r, k)))
      return;
    if (room[s] < cost(s, i, j) - cap(get(s, i)) - cap(get(s, j)) ||
        room[t] < cost(t, k, j) - cap(get(t, k)) - cap(get(t, j)))
      return;
    int extra = popcount(get(s, j)) + popcount(get(t, j)) - popcount(get(r, j));
    if (mode == 0 && extra > 0)
      return;
    take(s, i, j);
    take(t, k, j);
    room[r] -= cost(s, i, j) + cost(t, k, j) - cap(get(r, i)) - cap(get(r, j)) -
               cap(get(r, k));
    mask[r] |= (1u << i) | (1u << j) | (1u << k);
    picked.push_back(e);
    active += extra > 0;
    overlap += extra / 2;
  }
  void run(int mode, int32_t *control, int64_t *stats) {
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
                int extra = popcount(u) + popcount(v) - popcount(b);
                candidates++;
                cancels += extra > 0;
                if (mode == 0 && extra)
                  continue;
                int pr = cost(s, i, j) + cost(t, k, j) - cap(get(r, i)) -
                         cap(b) - cap(get(r, k));
                int ps = cost(s, i, j) - cap(get(s, i)) - cap(get(s, j));
                int pt = cost(t, k, j) - cap(get(t, k)) - cap(get(t, j));
                if (pr > room[r] || ps > room[s] || pt > room[t])
                  continue;
                int score = pr + ps + pt;
                if (mode == 2)
                  score += extra * 3;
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
    if (mode == 1 || mode == 2) {
      auto backupMask = mask;
      auto backupRoom = room;
      for (auto &b : bucket)
        for (auto &e : b)
          select(e, 0);
      int k = 0;
      for (auto e : picked)
        for (int v : {e.r, e.i, e.j, e.k, e.s, e.t})
          control[k++] = v;
      stats[4] = picked.size();
      picked.clear();
      mask.swap(backupMask);
      room.swap(backupRoom);
    }
    for (auto &b : bucket)
      for (auto &e : b)
        select(e, mode);
  }
};
extern "C" int search(int rows, int n, int budget, int mode, const U *codes,
                      const int32_t *pre, int num, int32_t *out,
                      int32_t *control, int64_t *stats) {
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
  for (int h = 0; h < num; h++)
    a.take(pre[3 * h], pre[3 * h + 1], pre[3 * h + 2]);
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
  a.run(mode, control, stats);
  int k = 0;
  for (auto e : a.picked)
    for (int v : {e.r, e.i, e.j, e.k, e.s, e.t})
      out[k++] = v;
  stats[0] = a.candidates;
  stats[1] = a.cancels;
  stats[2] = a.active;
  stats[3] = a.overlap;
  return a.picked.size();
}
