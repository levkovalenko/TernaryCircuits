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
    std::mt19937 rng(190026);
    int fallback=0;
    for(int test=0;test<356;test++) {
        Bit22 t{};
        block_q8_0 a[4]{};
        float ref[16]{},got[16]{};
        for(int h=0;h<4;h++) {
            a[h].d=_cvtss_sh(float(1<<h),0);
            for(auto &x:a[h].qs) x=test<256?test-128:int(rng()%256)-128;
            for(int j=0;j<16;j++) {
                t.scale[j]=_cvtss_sh(1.f,0);
                uint8_t u[32];
                for(int i=0;i<32;i++) {
                    int w=test%3==0?j%3-1:test%3==1?0:int(rng()%3)-1;
                    u[i]=w+1;
                    ref[j]+=w*a[h].qs[i]*(1<<h);
                }
                bit_encode22(t,u,j,h);
            }
            fallback+=t.bias[h]==255;
        }
        bit_run26(&t,1,a,got);
        for(int j=0;j<16;j++) if(got[j]!=ref[j]) return 1;
    }
    if(fallback==0 || fallback==356*4) return 2;
    printf("Boolean: 5696 outputs match scalar dots, %d fallback groups\n",fallback);
}
