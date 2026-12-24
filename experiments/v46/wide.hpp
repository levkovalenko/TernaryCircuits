#pragma once
// Reorder a group of Q8 activations once. Keep the four independent dot
// products and their FP32 reduction in the same order as seven42.
struct Slice46 {
    int bias;
    float scale;
    int x[8];
};
template<int B> static inline void wide46(const Seven42 *t,int nt,const block_q8_0 *a,
                                         int stride,float **y,int n){
    alignas(64) Slice46 q[4][128];
    for(int b=0;b<n;b++) for(int h=0;h<4;h++){
        const auto &v=a[b*stride+h];
        auto &d=q[h][b];
        const int f=1<<(2*h);
        d.bias=-f*std::accumulate(v.qs,v.qs+32,0);
        d.scale=_cvtsh_ss(v.d)/f;
        memcpy(d.x,v.qs,32);
    }
    for(int r=0;r<nt;r++){
        __m512i w[8];
        expand42(t[r],w);
        for(int b=0;b<n;b+=B){
            __m512 dot[B];
            #pragma GCC unroll 4
            for(int h=0;h<4;h++){
                __m512i z[B];
                const auto *v=&q[h][b];
                #pragma GCC unroll 8
                for(int j=0;j<B;j++) z[j]=_mm512_set1_epi32(v[j].bias);
                #pragma GCC unroll 8
                for(int k=0;k<8;k++){
                    auto plane=w[k]&_mm512_set1_epi8(3<<(2*h));
                    #pragma GCC unroll 8
                    for(int j=0;j<B;j++)
                        z[j]=_mm512_dpbusd_epi32(z[j],plane,_mm512_set1_epi32(v[j].x[k]));
                }
                #pragma GCC unroll 8
                for(int j=0;j<B;j++){
                    auto x=_mm512_cvtepi32_ps(z[j]),s=_mm512_set1_ps(v[j].scale);
                    dot[j]=h?_mm512_fmadd_ps(x,s,dot[j]):_mm512_mul_ps(x,s);
                }
            }
            #pragma GCC unroll 8
            for(int j=0;j<B;j++) finish22(y[b+j]+16*r,dot[j],t[r].scale);
        }
    }
}
