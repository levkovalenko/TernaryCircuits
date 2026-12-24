#pragma once
// Process one Q8 vector. Keep the 7-bit index format, scale order and bias.
template<int D, bool Fuse, bool Stream>
static inline void single47(const Seven42 *t,int nt,const block_q8_0 *a,float *y){
    alignas(64) int x[8][4];
    int bias[4]; float scale[4];
    for(int h=0;h<4;h++){
        const int f=1<<(2*h);
        bias[h]=-f*std::accumulate(a[h].qs,a[h].qs+32,0);
        scale[h]=_cvtsh_ss(a[h].d)/f;
        for(int k=0;k<8;k++) memcpy(&x[k][h],a[h].qs+4*k,4);
    }
    const auto lo=_mm512_load_si512(lut42.data),hi=_mm512_load_si512(lut42.data+64);
    for(int r=0;r<nt;r++){
        if constexpr(D>0){
            if(r+D<nt) {
                const char *p=reinterpret_cast<const char *>(t+r+D);
                for(int l=0;l<480;l+=64) _mm_prefetch(p+l,_MM_HINT_T0);
            }
        }
        __m512i z[4],w[8];
        for(int h=0;h<4;h++) z[h]=_mm512_set1_epi32(bias[h]);
        if constexpr(!Stream) expand42(t[r],w);
        auto top=_mm512_setzero_si512();
        #pragma GCC unroll 8
        for(int k=0;k<8;k++){
            __m512i v;
            if constexpr(Stream){
                auto index=top;
                if(k<7){
                    index=_mm512_loadu_si512(t[r].idx[k]);
                    top=_mm512_ternarylogic_epi32(top,_mm512_srli_epi16(index,7-k),
                                                _mm512_set1_epi8(1<<k),0xf8);
                }
                v=_mm512_permutex2var_epi8(lo,index,hi);
            }else v=w[k];
            #pragma GCC unroll 4
            for(int h=0;h<4;h++){
                auto part=v&_mm512_set1_epi8(3<<(2*h));
                if constexpr(Fuse){
                    asm("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(z[h]) : "v"(part),"m"(x[k][h]));
                }else z[h]=_mm512_dpbusd_epi32(z[h],part,_mm512_set1_epi32(x[k][h]));
            }
        }
        auto dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[0]),_mm512_set1_ps(scale[0]));
        for(int h=1;h<4;h++) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]),_mm512_set1_ps(scale[h]),dot);
        finish22(y+16*r,dot,t[r].scale);
    }
}
