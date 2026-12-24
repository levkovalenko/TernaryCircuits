#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <vector>

namespace packing {
using namespace std;

// A move owns three private slots and reads two two-slot donor sums.
struct Move {
    array<int, 7> slot;
    array<int, 3> row, charge;
};
struct Cell {
    int mate = -1;
    int count = 0;
    int owners = 0; // XOR of active IDs: valid as a single ID iff count == 1.
};
struct Plan {
    const vector<Move>& moves;
    vector<int> room;
    vector<Cell> cells;
    vector<uint8_t> active;
    int size = 0, swaps = 0, fills = 0;

    Plan(const vector<Move>& m, const vector<int>& slack, int n)
        : moves(m), room(slack), cells(slack.size() * n), active(m.size()) {}

    // -1: free or same donor, -2: multiple blockers, otherwise the only blocker.
    // Remaining depth is checked separately, including after each exchange.
    int blocker(const Move& m) const {
        int found = -1;
        for (int j = 0; j < 7; ++j) {
            const Cell& c = cells[m.slot[j]];
            if (!c.count || (j >= 3 && c.mate == m.slot[j + (j % 2 ? 1 : -1)]))
                continue;
            if (c.count > 1 || (found != -1 && found != c.owners))
                return -2;
            found = c.owners;
        }
        return found;
    }

    bool fits(int id) const {
        const auto& m = moves[id];
        if (active[id] || blocker(m) != -1 || room[m.row[0]] < m.charge[0])
            return false;
        for (int j : {1, 2})
            if (!cells[m.slot[2*j+1]].count && room[m.row[j]] < m.charge[j])
                return false;
        return true;
    }

    // Reversible update. Donors are charged on first use and refunded on last use.
    void change(int id, int sign) {
        assert((sign == 1 && !active[id]) || (sign == -1 && active[id]));
        const auto& m = moves[id];
        active[id] = sign == 1;
        size += sign;
        room[m.row[0]] -= sign * m.charge[0];
        for (int j = 0; j < 7; ++j) {
            auto& c = cells[m.slot[j]];
            c.count += sign;
            c.owners ^= id;
            assert(c.count >= 0);
            if (j < 3) continue;
            c.mate = c.count ? m.slot[j + (j % 2 ? 1 : -1)] : -1;
            if (j % 2 && c.count == (sign == 1 ? 1 : 0))
                room[m.row[j/2]] -= sign * m.charge[j/2];
        }
    }

    bool exchange(int drop, const vector<int>& pool) {
        if (!active[drop] || pool.size() < 2) return false;
        change(drop, -1);
        // Even a negative charge on the removed recipient must be respected.
        const int row = moves[drop].row[0];
        for (int a : pool) {
            if (!fits(a)) continue;
            change(a, 1);
            for (int b : pool) {
                if (!fits(b)) continue;
                change(b, 1);
                if (room[row] >= 0) {
                    ++swaps;
                    return true;
                }
                change(b, -1);
            }
            change(a, -1);
        }
        change(drop, 1);
        return false;
    }

    void greedy(const vector<int>& order) {
        for (int id : order)
            if (fits(id)) change(id, 1);
    }

    void improve(const vector<int>& order, int passes) {
        vector<vector<int>> pools(moves.size());
        for (int pass = 0; pass < passes; ++pass) {
            int before = size;
            for (int id : order) {
                pools[id].clear();
            }
            for (int id : order) {
                if (active[id]) continue;
                int drop = blocker(moves[id]);
                if (drop >= 0) pools[drop].push_back(id);
            }
            for (int id : order) exchange(id, pools[id]);
            int after = size;
            greedy(order);
            fills += size - after;
            if (before == size) break;
        }
    }
};

// Low contention first. Count occurrences even if two reads might be compatible.
inline vector<int> rare_first(const vector<Move>& moves, int slots) {
    vector<int> degree(slots), order(moves.size());
    iota(order.begin(), order.end(), 0);
    for (const auto& m : moves)
        for (int s : m.slot) ++degree[s];
    vector<int64_t> score(moves.size());
    for (int id : order)
        for (int s : moves[id].slot) score[id] += degree[s];
    stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return score[a] < score[b];
    });
    return order;
}
} // namespace packing
