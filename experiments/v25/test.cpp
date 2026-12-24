#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstring>
#include <random>
#include <cstdio>
#include <vector>
#define TC17_KERNEL_TEST
#include "tc17.hpp"

int main() {
    using namespace tc17;
    std::mt19937 rng(170025);
    for(int test=0;test<100;test++) {
        Tile tiles[3]{};
        block_q8_0 a[40]{};
        float ref[5][48]{},got[5][48]{};
        float *out[5];
        for(auto &t:tiles) {
            for(auto &s:t.scale) s=_cvtss_sh((rng()%100+1)*0.01f,0);
            for(auto &v:t.code) for(int h=0;h<4;h++) v|=(rng()%3)<<(2*h);
        }
        for(int b=0;b<5;b++) {
            out[b]=got[b];
            for(int i=0;i<8;i++) { auto &q=a[b*8+i];
                q.d=_cvtss_sh((rng()%64+1)*0.01f,0);
                for(auto &v:q.qs) v=test==0?-128:test==1?127:int(rng()%256)-128;
            }
            for(int i=0;i<48;i++) ref[b][i]=got[b][i]=float(i-9);
            planes(tiles,a+8*b,ref[b],0,3);
        }
        multi25<5>(tiles,3,a,8,out);
        if(memcmp(ref,got,sizeof(ref))) return 1;
    }
    puts("VNNI: 24000 float outputs match planes() byte for byte");
}
