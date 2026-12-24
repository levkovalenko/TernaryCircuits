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
#include "../v42/seven.hpp"
#include "kernel42.hpp"
#include "../v43/joint43.hpp"
#include "rank.hpp"
}
#endif
int main(){
    std::mt19937 rng(44);
    int hit=0,miss=0;
    for(int round=0;round<384;round++){
        constexpr int tiles=4;
        Joint43 a[tiles]; Seven42 b[tiles]; Tile ref[tiles];
        for(int i=0;i<tiles;i++) for(int j=0;j<16;j++){
            uint8_t u[128];
            for(int k=0;k<128;k++) u[k]=round<3?round:rng()%3;
            if(round>=3 && round<84) for(int h=0,n=round-3;h<4;h++,n/=3) std::fill_n(u+32*h,32,n%3);
            a[i].scale[j]=b[i].scale[j]=ref[i].scale[j]=_cvtss_sh((1+rng()%80)*0.01f,0);
            encode43(a[i],j,u);encode42(b[i],j,u);
            for(int k=0;k<32;k++) ref[i].code[64*(k/4)+4*j+k%4]=u[k]+4*u[k+32]+16*u[k+64]+64*u[k+96];
        }
        for(int i=0;i<tiles;i++){
            __m512i w[8];
            expand42(b[i],w);assert(!memcmp(w,ref[i].code,512));
        }
        block_q8_0 q[20];
        float f[5][tiles*16],out[5][tiles*16],start[5][tiles*16],*p[5];
        for(int i=0;i<5;i++){
            for(int h=0;h<4;h++){
                auto &x=q[i*4+h];
                x.d=_cvtss_sh((1+rng()%50)*0.001f,0);
                for(auto &v:x.qs) v=i==0?-128:i==1?127:i==2?int(rng()%51)-25:int(rng()%256)-128;
            }
            p[i]=out[i];
            for(int j=0;j<tiles*16;j++) f[i][j]=start[i][j]=0.1f*(j%13);
            planes(ref,q+i*4,f[i],0,tiles);
        }
        for(int path=0;path<6;path++){
            memcpy(out,start,sizeof(out));
            if(path==0)seven42<5>(b,tiles,q,4,p);
            if(path==1)for(int j=0;j<5;j++)seven42<1>(b,tiles,q+j*4,4,p+j);
            if(path==2)for(int j=0;j<5;j++)joint43<false>(a,tiles,q+j*4,p[j]);
            if(path==3)for(int j=0;j<5;j++){
                int n=joint43<true>(a,tiles,q+j*4,p[j]);hit+=n;miss+=8-n;
            }
            if(path>=4){
                for(int j=0;j<4;j+=2){
                    if(path==4) pair44<false>(a,tiles,q+j*4,q+j*4+4,p[j],p[j+1]);
                    else pair44<true>(a,tiles,q+j*4,q+j*4+4,p[j],p[j+1]);
                }
                joint43<false>(a,tiles,q+16,p[4]);
            }
            if(memcmp(f,out,sizeof(f))){
                for(int i=0;i<5;i++) for(int j=0;j<tiles*16;j++){
                    if(memcmp(&f[i][j],&out[i][j],sizeof(float))){
                        fprintf(stderr,"round %d path %d token %d row %d %a vs %a\n",
                                round,path,i,j,f[i][j],out[i][j]);
                        return 1;
                    }
                }
            }
        }
    }
    assert(hit>0 && miss>0);
    printf("81 codes, 1536 tiles, 122880 scaled outputs per path x 6, prefix %d fallback %d\n",hit,miss);
}
