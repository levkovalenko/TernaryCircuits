#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstring>
#include <random>
#include <cstdio>
#include <vector>
#include <cassert>
#define TC17_KERNEL_TEST
#include "tc17.hpp"
using namespace tc17;
#ifndef TC_EXTRA44
namespace tc17 {
#include "seven.hpp"
#include "kernel42.hpp"
}
#endif
// Decode only. Make all eight registers observable in identical stores.
extern "C" __attribute__((noinline)) void decode_v42(const Seven42 *t,__m512i *out){
    expand42(*t,out);
}
extern "C" __attribute__((noinline)) void decode_v39(const Hybrid39 *t,__m512i *out){
    expand39(*t,out);
}
