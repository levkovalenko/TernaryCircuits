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
    alignas(64) uint8_t a[64],y[64],v[2][64];
    for(int z=0;z<6561;z+=64){
        for(int i=0;i<64;i++){int n=(z+i)%6561;a[i]=n%27;y[i]=n/27;}
        auto d=decode39(_mm512_load_si512(a),_mm512_load_si512(y));
        _mm512_store_si512(v[0],d.lo);
        _mm512_store_si512(v[1],d.hi);
        for(int i=0;i<64;i++) for(int p=0;p<2;p++){
            int t=p?y[i]/9:a[i];
            assert(v[p][i]==(t%3+4*(t/3%3)+16*(t/9)+64*(p?(y[i]/3%3):y[i]%3)));
        }
    }
    std::mt19937 rng(39);
    for(int r=0;r<256;r++){
        Hybrid39 t[3]{};
        Tile ref[3]{};
        for(int k=0;k<3;k++) for(int j=0;j<16;j++){
            uint8_t u[128];
            for(auto &x:u) x=r<3?r:rng()%3;
            encode39(t[k],j,u);
            ref[k].scale[j]=t[k].scale[j]=_cvtss_sh((1+rng()%80)*0.01f,0);
            for(int i=0;i<32;i++) ref[k].code[(i/4)*64+4*j+i%4]=u[i]+4*u[i+32]+16*u[i+64]+64*u[i+96];
        }
        for(int k=0;k<3;k++){
            __m512i z[8];
            expand39(t[k],z);
            assert(!memcmp(z,ref[k].code,512));
        }
        block_q8_0 x[5][4]{};
        float f[5][48]{},g[5][48]{},*out[5];
        for(int i=0;i<5;i++){
            out[i]=g[i];
            for(auto &b:x[i]){
                b.d=_cvtss_sh(0.003f*(1+rng()%50),0);
                for(auto &q:b.qs) q=i==0?-128:i==1?127:int(rng()%256)-128;
            }
            planes(ref,x[i],f[i],0,3);
        }
        hybrid39<5>(t,3,x[0],4,out);
        assert(!memcmp(f,g,sizeof(f)));
        memset(g,0,sizeof(g));
        for(int i=0;i<5;i++) hybrid39<1>(t,3,x[i],4,out+i);
        assert(!memcmp(f,g,sizeof(f)));
    }
    puts("6561 codes, 768 tiles, 61440 scaled outputs per path match V17");
}
