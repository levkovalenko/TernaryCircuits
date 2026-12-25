#pragma once
// Each output tile stores [token][row mod 16] while the reduction over g is live.
struct alignas(64) Inputs66 {
    struct Slice { int bias; float scale; int x[8]; };
    Slice v[4][128];
};
template<bool Reverse> struct Basis66 {
    alignas(64) uint8_t lut[128]{};
    static constexpr int origin=Reverse?2:1;
    static constexpr int shift(int h){return 2*(Reverse?3-h:h);}
    constexpr Basis66(){
        for(int i=0;i<81;i++){
            int t=i;
            for(int h=0;h<4;h++,t/=3) lut[i]|=(t%3+origin-1)<<shift(h);
        }
    }
};
template<bool Rev> static inline void prepare66(Inputs66 &dst,const block_q8_0 *q,int stride,int n){
    for(int h=0;h<4;h++) for(int b=0;b<n;b++){
        const auto &v=q[b*stride+h];
        auto &d=dst.v[h][b];
        const int f=1<<Basis66<Rev>::shift(h);
        d.bias=-Basis66<Rev>::origin*f*std::accumulate(v.qs,v.qs+32,0);
        d.scale=_cvtsh_ss(v.d)/f;
        memcpy(d.x,v.qs,32);
    }
}
template<bool Rev> static inline void unpack66(const Seven42 &t,__m512i *w){
    static constexpr Basis66<Rev> basis{};
    const auto lo=_mm512_load_si512(basis.lut),hi=_mm512_load_si512(basis.lut+64);
    auto top=_mm512_setzero_si512();
    #pragma GCC unroll 7
    for(int k=0;k<7;k++){
        auto id=_mm512_loadu_si512(t.idx[k]);
        top=_mm512_ternarylogic_epi32(top,_mm512_srli_epi16(id,7-k),_mm512_set1_epi8(1<<k),0xf8);
        w[k]=_mm512_permutex2var_epi8(lo,id,hi);
    }
    w[7]=_mm512_permutex2var_epi8(lo,top,hi);
}
template<int B,bool Rev,bool Fuse> static inline void update66(
        const Seven42 &t,const Inputs66 &q,__m512 *sum,int n,bool first){
    __m512i w[8];
    unpack66<Rev>(t,w);
    const auto weight_scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t.scale));
    for(int b=0;b<n;b+=B){
        __m512 dot[B];
        #pragma GCC unroll 4
        for(int h=0;h<4;h++){
            const auto v=&q.v[h][b];
            __m512i z[B];
            #pragma GCC unroll 8
            for(int j=0;j<B;j++) z[j]=_mm512_set1_epi32(v[j].bias);
            #pragma GCC unroll 8
            for(int k=0;k<8;k++){
                auto plane=w[k]&_mm512_set1_epi8(3<<Basis66<Rev>::shift(h));
                #pragma GCC unroll 8
                for(int j=0;j<B;j++){
                    if constexpr(Fuse) asm("vpdpbusd %2%{1to16%}, %1, %0" :
                            "+v"(z[j]) : "v"(plane),"m"(v[j].x[k]));
                    else z[j]=_mm512_dpbusd_epi32(z[j],plane,_mm512_set1_epi32(v[j].x[k]));
                }
            }
            #pragma GCC unroll 8
            for(int j=0;j<B;j++){
                auto x=_mm512_cvtepi32_ps(z[j]),s=_mm512_set1_ps(v[j].scale);
                dot[j]=h?_mm512_fmadd_ps(x,s,dot[j]):_mm512_mul_ps(x,s);
            }
        }
        #pragma GCC unroll 8
        for(int j=0;j<B;j++) sum[b+j]=_mm512_fmadd_ps(dot[j],weight_scale,
                                      first?_mm512_setzero_ps():sum[b+j]);
    }
}
struct Scratch66 {
    Inputs66 inputs[136]; // largest ng in the pinned model
    alignas(64) __m512 accum[32][128];
};
static Scratch66 &scratch66(){
    // One inference thread per process, as in V47.
    static Scratch66 buf;
    return buf;
}
template<int B,bool Rev,bool Fuse,int Stripe>
static __attribute__((noinline)) void tensor66(const Seven42 *t,int rows,int ng,
                                              const block_q8_0 *q,float **y,int n){
    GGML_ASSERT(n>0 && n<=128 && n%B==0 && ng<=136 && rows%16==0);
    static_assert(Stripe<=32);
    auto &s=scratch66();
    for(int g=0;g<ng;g++) prepare66<Rev>(s.inputs[g],q+4*g,4*ng,n);
    int nt=rows/16;
    for(int r=0;r<nt;r+=Stripe){
        int count=std::min(nt-r,Stripe);
        for(int g=0;g<ng;g++) for(int j=0;j<count;j++)
            update66<B,Rev,Fuse>(t[g*nt+r+j],s.inputs[g],s.accum[j],n,g==0);
        for(int b=0;b<n;b++) for(int j=0;j<count;j++)
            _mm512_storeu_ps(y[b]+16*(r+j),s.accum[j][b]);
    }
}
