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
int main(){
    std::mt19937 rng(38);
    for(int r=0;r<1024;r++){
        block_q8_0 x[4]{};
        for(auto &a:x) for(auto &v:a.qs) v=r==0?-128:r==1?127:int(rng()%256)-128;
        alignas(64) int16_t lut[4][384],ref[4][384];
        prepare38(lut,x);
        for(int h=0;h<4;h++) for(int k=0;k<4;k++) make35(ref[h]+96*k,x[h].qs+8*k);
        assert(!memcmp(ref,lut,sizeof(lut)));
    }
    puts("1024 blocks x 1536 int16 match V35");
}
