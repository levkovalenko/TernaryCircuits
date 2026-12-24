#include "packing.hpp"
#include <iostream>

using namespace packing;
int main() {
    // All share recipient row 0. First move blocks two compatible alternatives.
    const vector<Move> moves{
        {{0,1,2, 8,9, 16,17}, {0,1,2}, {1,1,1}},
        {{0,3,4, 8,11, 19,20}, {0,1,2}, {1,1,1}},
        {{1,5,6, 9,13, 21,22}, {0,1,2}, {1,1,1}}
    };
    vector<int> order{0,1,2};
    Plan p(moves, {2,2,2}, 8);
    p.greedy(order);
    assert(p.size == 1 && p.active[0]);
    p.improve(order, 4);
    assert(p.size == 2 && p.swaps == 1 && p.active[1] && p.active[2]);
    assert(p.room == vector<int>({0,0,0}));
    // Failed exchange must restore all resources.
    Plan limited(moves, {1,2,2}, 8);
    limited.greedy(order);
    limited.improve(order, 4);
    assert(limited.size == 1 && limited.active[0]);
    assert(limited.room == vector<int>({0,1,1}));
    limited.change(0,-1);
    for (auto c : limited.cells) assert(c.count == 0 && c.owners == 0 && c.mate == -1);

    // Reversed donor orientation, one charge, two readers, last-use refund.
    const vector<Move> shared{
        {{0,1,2, 8,9, 16,17}, {0,1,2}, {1,1,1}},
        {{25,24,27, 9,8, 35,32}, {3,1,4}, {1,1,1}},
        {{8,9,10, 0,1, 17,18}, {1,0,2}, {1,1,1}}
    };
    Plan q(shared, {1,1,2,1,1}, 8);
    q.greedy({0,1});
    assert(q.size == 2 && q.room[1] == 0);
    assert(q.blocker(shared[2]) == -2);
    q.change(0,-1);
    assert(q.room[1] == 0 && q.blocker(shared[2]) == 1);
    q.change(1,-1);
    assert(q.room[1] == 1 && q.fits(2));
    std::cout << "Exchange, rollback, sharing and refund OK\n";
}
