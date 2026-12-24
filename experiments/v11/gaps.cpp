// Fixed order. Each nonempty gap between consecutive uses can be dropped
// for one extra addition. The load of the use rows themselves is mandatory.
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

extern "C" int evict(int m, const int32_t* mandatory, int count,
                     const int32_t* gaps, int limit, uint8_t* dropped) {
    std::priority_queue<std::pair<int,int>> active;
    std::vector<int> expire(m+1, 0);
    int load = 0, pos = 0, misses = 0;
    for (int row = 0; row < m; ++row) {
        if (mandatory[row] > limit) return -1;
        load -= expire[row];
        while (pos < count && gaps[2*pos] == row) {
            int end = gaps[2*pos+1];
            if (end < row || end >= m) return -2;
            active.emplace(end, pos++);
            ++expire[end+1];
            ++load;
        }
        while (load + mandatory[row] > limit) {
            if (active.empty() || active.top().first < row) return -3;
            auto [end, id] = active.top();
            active.pop();
            dropped[id] = 1;
            --expire[end+1];
            --load;
            ++misses;
        }
    }
    return pos == count ? misses : -4;
}
