// One thread only. Keep names by value since a scheduler may recycle tensors.
#include <string>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include "hooks.h"
struct Event {
    char name[GGML_MAX_NAME], src[GGML_MAX_NAME];
    const char *op, *type;
    int fused;
    int64_t start, end, q8;
};
static Event events[32768];
static int used_events;
static int64_t q8_ns, first_q8, last_q8;
extern "C" void tc_quant(int64_t start, int64_t end) {
    if (start < last_q8 || end < start) std::abort();
    if (!q8_ns) first_q8 = start;
    q8_ns += end - start;
    last_q8 = end;
}
extern "C" void tc_node(const ggml_tensor *node, int fused, int64_t start, int64_t end) {
    if (used_events >= 32768 || end < start || (used_events && start < events[used_events-1].end))
        std::abort();
    if (q8_ns && (first_q8 < start || last_q8 > end || q8_ns > end - start)) std::abort();
    Event &e = events[used_events++];
    auto *src = node->src[0];
    memcpy(e.name,node->name,sizeof e.name);
    if (src) memcpy(e.src,src->name,sizeof e.src);
    else e.src[0] = 0;
    e.op = ggml_op_name(node->op);
    e.type = src ? ggml_type_name(src->type) : "-";
    e.fused = fused;
    e.start = start;
    e.end = end;
    e.q8 = q8_ns;
    q8_ns = 0;
}
static void flush_events(const std::string &prefix, int run, int pos) {
    static std::ofstream out(prefix+".tsv");
    if (!used_events || q8_ns) std::abort();
    if (run >= 0) {
        for (int i=0; i<used_events; ++i) {
            const auto &e=events[i];
            out<<run<<'\t'<<pos<<'\t'<<e.op<<'\t'<<e.name<<'\t'<<e.src<<'\t'<<e.type
               <<'\t'<<e.fused<<'\t'<<e.start<<'\t'<<e.end<<'\t'<<e.q8<<'\n';
        }
        out.flush();
        if (!out) std::abort();
    }
    used_events=0;
}
