#pragma once
#include <stdlib.h>
#include <time.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void tc_node(const struct ggml_tensor *node, int fused, int64_t start, int64_t end);
void tc_quant(int64_t start, int64_t end);
#ifdef __cplusplus
}
#endif
static inline int64_t tc_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (int64_t)t.tv_sec*1000000000 + t.tv_nsec;
}
