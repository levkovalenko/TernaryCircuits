#pragma once
#include "lookup.hpp"
// One storage format for both phases. Expand four ternary coefficients
// to bytes for VNNI, amortizing each expansion over up to 32 tokens.
template<bool Packed> static inline void expand62(const Block61<Packed>&tile,int h,__m512i w[4][8]){
    __m512i last=_mm512_setzero_si512();
    #pragma GCC unroll 8
    for(int j=0;j<8;j++){
        __m512i id;
        if(Packed && j==7) id=last;
        else {
            id=_mm512_loadu_si512(tile.index[h][j]);
            if(Packed) last|=_mm512_srli_epi16(id,7-j)&_mm512_set1_epi8(1<<j);
        }
        auto lo=_mm512_load_si512(lut42.data),hi=_mm512_load_si512(lut42.data+64);
        auto v=_mm512_permutex2var_epi8(lo,id,hi);
        auto mask=_mm512_set1_epi8(3);
        auto a=v&mask,b=_mm512_srli_epi16(v,2)&mask;
        auto c=_mm512_srli_epi16(v,4)&mask,d=_mm512_srli_epi16(v,6)&mask;
        auto ab=_mm512_unpacklo_epi8(a,b),cd=_mm512_unpacklo_epi8(c,d);
        w[0][j]=_mm512_unpacklo_epi16(ab,cd);
        w[1][j]=_mm512_unpackhi_epi16(ab,cd);
        ab=_mm512_unpackhi_epi8(a,b); cd=_mm512_unpackhi_epi8(c,d);
        w[2][j]=_mm512_unpacklo_epi16(ab,cd);
        w[3][j]=_mm512_unpackhi_epi16(ab,cd);
    }
}
template<bool Packed> static __attribute__((noinline)) void prefill62(
        const Block61<Packed>*t,int nt,const block_q8_0 *q,int stride,float **y,int n){
    struct Slice { int x[8]; int bias; float scale; };
    Slice a[4][32];
    for(int h=0;h<4;h++) for(int b=0;b<n;b++){
        auto &v=q[b*stride+h];
        memcpy(a[h][b].x,v.qs,32);
        a[h][b].bias=-std::accumulate(v.qs,v.qs+32,0);
        a[h][b].scale=_cvtsh_ss(v.d);
    }
    for(int i=0;i<nt;i++){
        __m512 dot[32][4];
        for(int h=0;h<4;h++){
            __m512i w[4][8];
            expand62(t[i],h,w);
            for(int b=0;b<n;b++){
                const auto &v=a[h][b];
                __m512i z[4];
                for(int p=0;p<4;p++) z[p]=_mm512_set1_epi32(v.bias);
                #pragma GCC unroll 8
                for(int j=0;j<8;j++){
                    auto x=_mm512_set1_epi32(v.x[j]);
                    #pragma GCC unroll 4
                    for(int p=0;p<4;p++) z[p]=_mm512_dpbusd_epi32(z[p],w[p][j],x);
                }
                for(int p=0;p<4;p++){
                    auto f=_mm512_cvtepi32_ps(z[p]),s=_mm512_set1_ps(v.scale);
                    dot[b][p]=h?_mm512_fmadd_ps(f,s,dot[b][p]):_mm512_mul_ps(f,s);
                }
            }
        }
        auto order=_mm512_setr_epi32(0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23);
        for(int b=0;b<n;b++) for(int j=0;j<4;j+=2){
            auto u=dot[b][j],v=dot[b][j+1];
            finish22(y[b]+64*i+16*j,_mm512_permutex2var_ps(u,order,v),t[i].scale+16*j);
            finish22(y[b]+64*i+16*j+16,_mm512_permutex2var_ps(u,_mm512_add_epi32(order,_mm512_set1_epi32(8)),v),t[i].scale+16*j+16);
        }
    }
}
template<bool Packed> static void product62(const void *src,int rows,int ng,const block_q8_0 *q,float **y,int n){
    for(int b=0;b<n;b++) std::fill_n(y[b],rows,0.f);
    int nt=rows/64;
    for(int g=0;g<ng;g++){
        auto t=static_cast<const Block61<Packed> *>(src)+g*nt;
        if(n==1) group61(t,nt,q+4*g,y[0]);
        else prefill62(t,nt,q+4*g,4*ng,y,n);
    }
}
template<bool Packed> static void pack62(void *dst,const uint8_t *src,int rows,int ng){
    GGML_ASSERT(rows%64==0);
    for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
        const auto p=src+(size_t(r)*ng+g)*28;
        uint8_t u[128];
        unpack(p,u);
        encode61(static_cast<Block61<Packed> *>(dst)[(size_t(g)*rows+r)/64],r%64,u,get(p+26));
    }
}
