#pragma once
// Reverse the V66 basis once at pack time. Keep all four broadcast
// operands for the same VNNI step adjacent, then advance k.
struct alignas(64) Quartet81 {
    struct Plane {int bias[4];float scale[4];int x[8][4];};
    Plane plane[4];
};
static_assert(sizeof(Quartet81)==640);
static inline void prepare81(Quartet81 &v,const block_q8_0 *a,int stride){
    for(int h=0;h<4;h++){
        auto &p=v.plane[h];
        const int f=1<<Basis66<true>::shift(h);
        for(int j=0;j<4;j++){
            auto &q=a[j*stride+h];
            p.bias[j]=-2*f*std::accumulate(q.qs,q.qs+32,0);
            p.scale[j]=_cvtsh_ss(q.d)/f;
            for(int k=0;k<8;k++) memcpy(&p.x[k][j],q.qs+4*k,4);
        }
    }
}
static inline void update81(const Seven42 &t,const Quartet81 *in,__m512 *sum,int n,bool first){
    __m512i w[8];
    unpack66<true>(t,w);
    const auto weight_scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t.scale));
    for(int b=0;b<n;b+=4){
        __m512 dot[4];
        #pragma GCC unroll 1
        for(int h=0;h<4;h++){
            const auto &p=in[b/4].plane[h];
            __m512i z[4];
            #pragma GCC unroll 4
            for(int j=0;j<4;j++) z[j]=_mm512_set1_epi32(p.bias[j]);
            #pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto plane=w[k]&_mm512_set1_epi8(3<<Basis66<true>::shift(h));
                #pragma GCC unroll 4
                for(int j=0;j<4;j++) asm("vpdpbusd %2%{1to16%}, %1, %0":
                    "+v"(z[j]):"v"(plane),"m"(p.x[k][j]));
            }
            #pragma GCC unroll 4
            for(int j=0;j<4;j++){
                auto x=_mm512_cvtepi32_ps(z[j]),s=_mm512_set1_ps(p.scale[j]);
                dot[j]=h?_mm512_fmadd_ps(x,s,dot[j]):_mm512_mul_ps(x,s);
            }
        }
        #pragma GCC unroll 4
        for(int j=0;j<4;j++) sum[b+j]=_mm512_fmadd_ps(dot[j],weight_scale,
                                      first?_mm512_setzero_ps():sum[b+j]);
    }
}
static __attribute__((noinline)) void tensor81(const Seven42 *t,int rows,int ng,
                                              const block_q8_0 *q,float **y,int n){
    GGML_ASSERT(n>0 && n<=128 && n%4==0 && ng<=136 && rows%16==0);
    // Per-process storage as in V66, one inference thread.
    static Quartet81 inputs[136][32];
    auto &s=scratch66();
    for(int g=0;g<ng;g++) for(int b=0;b<n;b+=4)
        prepare81(inputs[g][b/4],q+4*(g+b*ng),4*ng);
    int nt=rows/16;
    for(int r=0;r<nt;r+=32){
        int count=std::min(nt-r,32);
        for(int g=0;g<ng;g++) for(int j=0;j<count;j++)
            update81(t[g*nt+r+j],inputs[g],s.accum[j],n,g==0);
        for(int b=0;b<n;b++) for(int j=0;j<count;j++)
            _mm512_storeu_ps(y[b]+16*(r+j),s.accum[j][b]);
    }
}
