#include <cmath>
#include "../node_profile/trace.hpp"

// Single CPU backend, synchronous execution and exactly one worker.
struct Edge { int id; int64_t ns; };
static Edge edges[2048];
static int edge_count;
static bool active;

extern "C" void tc_edge(int id) {
    if (!active) return;
    if (edge_count == 2048) std::abort();
    edges[edge_count++] = {id,tc_ns()};
}

static void flush_scopes(const std::string &prefix, int run, int pos, double start, double stop) {
    static std::ofstream out(prefix+".scopes");
    if (run >= 0) {
        auto emit = [&](int id, int64_t ns) {
            out << run << '\t' << pos << '\t' << id << '\t' << ns << '\n';
        };
        emit(0,std::llround(start*1e9));
        for (int i=0; i<edge_count; ++i) emit(edges[i].id,edges[i].ns);
        emit(0,std::llround(stop*1e9));
        out.flush();
        if (!out) std::abort();
    }
    edge_count = 0;
}
