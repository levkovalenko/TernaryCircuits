// Device-independent search over signed ternary coefficients. No target code
// emitted.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include "packing.hpp"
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
  int rows, n;
  vector<U> val;
  vector<int> room;
  vector<unsigned> mask;
  vector<vector<int>> peers;

  int freecell(int r, int i) { return !(mask[r] >> i & 1); }
  U get(int r, int i) { return val[r * n + i]; }
  int cost(int r, int i, int j) {
    return 2 * max(cap(get(r, i)), cap(get(r, j)));
  }
  void take(int r, int i, int j) {
    room[r] -= cost(r, i, j) - cap(get(r, i)) - cap(get(r, j));
    mask[r] |= (1u << i) | (1u << j);
  }
  vector<Edge> candidates() {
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
    vector<Edge> result;
    for (const auto& b : bucket) result.insert(result.end(), b.begin(), b.end());
    return result;
  }

  packing::Move move(const Edge& e) {
    auto [r, i, j, k, s, t] = e;
    int left = cost(s,i,j), right = cost(t,k,j);
    return {{r*n+i, r*n+j, r*n+k, s*n+i, s*n+j, t*n+k, t*n+j}, {r,s,t},
            {left+right-cap(get(r,i))-cap(get(r,j))-cap(get(r,k)),
             left-cap(get(s,i))-cap(get(s,j)), right-cap(get(t,k))-cap(get(t,j))}};
  }
};

extern "C" int optimize(int rows, int n, const U *codes, const int32_t *pre,
                        int num, int32_t *out, int capacity, int32_t *stats, int passes) {
  constexpr int budget = 128;
  if (n > 24 || rows > 40000 || n < 3 || rows <= 0)
    return -1;
  Solver a{};
  a.rows = rows;
  a.n = n;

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
  auto edges = a.candidates();
  vector<packing::Move> moves;
  moves.reserve(edges.size());
  for (const auto& e : edges) moves.push_back(a.move(e));
  vector<int> order(edges.size());
  iota(order.begin(), order.end(), 0);
  stats[0] = static_cast<int>(edges.size());
  // Expose the four plans for independent DAG construction and auditing.
  for (int rare = 0; rare < 2; ++rare) {
    if (rare) order = packing::rare_first(moves, rows*n);
    packing::Plan plan(moves, a.room, n);
    plan.greedy(order);
    for (int local = 0; local < 2; ++local) {
      if (local) plan.improve(order, passes);
      int mode = 2 * rare + local;
      if (plan.size > capacity) return -4;
      int k = 6 * mode * capacity;
      for (int id : order) if (plan.active[id]) {
        auto e = edges[id];
        for (int v : {e.r,e.i,e.j,e.k,e.s,e.t}) out[k++] = v;
      }
      stats[1+mode] = plan.size;
      stats[5+mode] = plan.swaps;
      stats[9+mode] = plan.fills;
    }
  }
  return 0;
}
