// Unit test for the production LUT and VNNI loops. No model file required.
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

template<int K> void test_table() {
    int len=1;
    for(int k=0;k<K;++k) len*=3;
    int8_t x[8]={-128,127,-127,0,45,33,-97,88};
    int tab[6561];
    tc17::table<K>(tab,x);
    for(int i=0;i<len;++i) {
        int want=0;
        for(int k=0,z=i;k<K;++k,z/=3) want+=(z%3-1)*x[k];
        GGML_ASSERT(want==tab[i]);
    }
}

template<bool Big> void test_rows() {
    std::mt19937 rng(481);
    auto decoder=ggml_get_type_traits(GGML_TYPE_PTQ1_0)->to_float;
    for(int trial=0;trial<100;++trial) {
        tc17::Tile program{}, lanes{};
        block_q8_0 a[4]{};
        float ref[16]{}, got[16]{}, fast[16]{};
        for(int h=0;h<4;++h) {
            a[h].d=_cvtss_sh(float(1<<h),0);
            for(auto & x:a[h].qs) x=int(rng()%256)-128;
        }
        for(int j=0;j<16;++j) {
            block_ptq1_0 raw{};
            for(auto & x:raw.qs) x=rng()%256;
            for(auto & x:raw.qh) x=rng()%256;
            program.scale[j]=lanes.scale[j]=raw.d=_cvtss_sh(1.0f,0);
            float w[128]; decoder(&raw,w,128);
            uint8_t u[128];
            tc17::unpack(reinterpret_cast<const uint8_t *>(&raw),u);
            for(int i=0;i<128;++i) GGML_ASSERT(u[i]-1==w[i]);
            for(int h=0;h<4;++h) {
                tc17::encode(program.code+128*h,u+32*h,j,Big);
                tc17::verify(program.code+128*h,u+32*h,j,Big);
                for(int k=0;k<32;++k) {
                    ref[j]+=w[32*h+k]*a[h].qs[k]*(1<<h);
                    lanes.code[64*(k/4)+4*j+k%4]|=u[32*h+k]<<(2*h);
                }
            }
        }
        tc17::graph<Big>(&program,a,got,0,1);
        tc17::planes(&lanes,a,fast,0,1);
        for(int i=0;i<16;++i) GGML_ASSERT(ref[i]==got[i] && got[i]==fast[i]);
    }
}
int main() {
    ggml_cpu_init();
    test_table<5>(); test_table<6>(); test_table<8>();
    test_rows<true>(); test_rows<false>();
    puts("7533 table entries and 3200 rows with four Q8_0 scales passed");
}
