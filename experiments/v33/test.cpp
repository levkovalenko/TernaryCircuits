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
#include <cassert>
int main() {
    using namespace tc17;
    std::mt19937 rng(33);
    for(int z=0;z<6561;z++) assert((z*6473>>19)==z/81);
    for(int run=0;run<100;run++) {
        block_q8_0 a[4]{};
        for(int h=0;h<4;h++) {
            a[h].d=_cvtss_sh((h+1)*0.051f,0);
            for(auto &x:a[h].qs) x=run==0?-128:run==1?127:int(rng()%256)-128;
        }
        Small33 tab[2];
        prepare33(tab[0],a[0].qs);
        prepare33(tab[1],a[0].qs+4);
        for(int b=0;b<=6560;b+=32) {
            alignas(64) uint16_t code[32];
            alignas(64) int16_t values[32];
            for(int j=0;j<32;j++) code[j]=(b+j)%6561;
            _mm512_store_si512(values,pair33(tab,_mm512_load_si512(code)));
            for(int j=0;j<32;j++) {
                int s=0;
                for(int l=0,n=code[j];l<8;l++,n/=3) s+=(n%3-1)*a[0].qs[l];
                assert(s==values[j]);
            }
        }
        constexpr int tiles=34;
        Dense22 data[tiles]{};
        float ref[tiles*16],got[tiles*16];
        for(auto &tile:data) for(int j=0;j<16;j++) {
            tile.scale[j]=_cvtss_sh(0.01f*(1+rng()%80),0);
            for(int h=0;h<4;h++) {
                uint8_t u[32];
                for(auto &k:u) k=run<3?run:rng()%3;
                encode22(tile,u,j,h,true);
            }
        }
        for(int i=0;i<tiles*16;i++) ref[i]=got[i]=0.1f*(i%13);
        Part22 p={data,ref,tiles};
        group22<false,4>(&p,1,a,0);
        p.y=got;
        group33(&p,1,a,0);
        assert(!memcmp(ref,got,sizeof(ref)));
    }
    puts("6561 codes x 100 input blocks, 54400 scaled outputs match");
}
