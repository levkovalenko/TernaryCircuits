#pragma once
#include "../node_profile/hooks.h"
#ifdef __cplusplus
extern "C" bool record_inputs;
extern "C" void tc_input(const struct ggml_tensor *w, const struct ggml_tensor *x,
                         int k, int start, int count, int groups, const void *q);
#endif
