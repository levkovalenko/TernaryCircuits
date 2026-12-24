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

template<bool Packed,int Big>
void test22(std::mt19937 & rng) {
    using namespace tc17;
    for(int test=0;test<50;++test) {
        Dense22 plan[3]{};
        Bit22 bit[3]{};
        block_q8_0 a[4]{};
        float ref[48]{},got[48]{},bits[48]{};
        for(int h=0;h<4;++h) {
            a[h].d=_cvtss_sh(float(1<<h),0);
            for(auto & x:a[h].qs) x=test==0?-128:test==1?127:int(rng()%256)-128;
        }
        for(int r=0;r<3;++r) for(int j=0;j<16;++j) {
            plan[r].scale[j]=bit[r].scale[j]=_cvtss_sh(1.f,0);
            for(int h=0;h<4;++h) {
                uint8_t u[32];
                for(int l=0;l<32;++l) {
                    int w=test<2?(j%3)-1:test==2?0:int(rng()%3)-1;
                    u[l]=w+1;
                    ref[r*16+j]+=w*a[h].qs[l]*(1<<h);
                }
                encode22(plan[r],u,j,h,h<Big);
                bit_encode22(bit[r],u,j,h);
            }
        }
        Part22 pieces[2]={{plan,got,2},{plan+2,got+32,1}};
        group22<Packed,Big>(pieces,2,a,0);
        bit_run22(bit,3,a,bits);
        for(int j=0;j<48;++j) if(ref[j]!=got[j] || ref[j]!=bits[j]) {fprintf(stderr,"packed=%d big=%d test=%d j=%d ref=%f got=%f bits=%f\n",int(Packed),Big,test,j,ref[j],got[j],bits[j]); exit(1);}
    }
}
int main() {
    ggml_cpu_init();
    std::mt19937 rng(2201);
    test22<false,4>(rng); test22<false,0>(rng);
    test22<true,4>(rng); test22<true,1>(rng); test22<true,0>(rng);
    puts("12000 rows, LUT and Boolean paths match exact signed reference");
}
