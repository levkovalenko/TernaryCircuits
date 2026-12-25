#pragma once
// The low 5 bits index a ternary triple. Bit 5 aliases both halves of a
// 64-byte lookup, bit 6 and the carry in bit 7 are ignored by VPERMB.
struct Tables73 {
    alignas(64) uint8_t plane[3][64]{};
    alignas(64) uint8_t combined[64]{};
    constexpr Tables73(){
        for(int i=0;i<64;i++){
            int u=i&31;
            for(int h=0;h<3;h++,u/=3){
                plane[h][i]=(u%3)<<(2*h);
                combined[i]|=plane[h][i];
            }
        }
    }
};
static constexpr Tables73 lut73{};

// Preserve V42 accumulator ordering. The last coefficient has step 32.
template<bool Direct>
static __attribute__((noinline)) void split73(const Seven42 *t,int nt,const block_q8_0 *a,float *y){
    int bias[4]; float scale[4];
    for(int h=0;h<4;h++){
        int f=h==3 ? 32 : 1<<(2*h);
        bias[h]=-f*std::accumulate(a[h].qs,a[h].qs+32,0);
        scale[h]=_cvtsh_ss(a[h].d)/f;
    }
    for(int r=0;r<nt;r++){
        __m512i z[4];
        for(int h=0;h<4;h++) z[h]=_mm512_set1_epi32(bias[h]);
        auto top=_mm512_setzero_si512();
        #pragma GCC unroll 8
        for(int k=0;k<8;k++){
            auto index=top;
            if(k<7){
                index=_mm512_loadu_si512(t[r].idx[k]);
                top=_mm512_ternarylogic_epi32(top,_mm512_srli_epi16(index,7-k),
                                              _mm512_set1_epi8(1<<k),0xf8);
            }
            __m512i triple;
            if constexpr(!Direct) triple=_mm512_permutexvar_epi8(index,_mm512_load_si512(lut73.combined));
            #pragma GCC unroll 4
            for(int h=0;h<4;h++){
                __m512i part;
                if(h==3) part=index&_mm512_set1_epi8(96);
                else if constexpr(Direct)
                    part=_mm512_permutexvar_epi8(index,_mm512_load_si512(lut73.plane[h]));
                else part=triple&_mm512_set1_epi8(3<<(2*h));
                auto x=_mm512_broadcastd_epi32(_mm_loadu_si32(a[h].qs+4*k));
                z[h]=_mm512_dpbusd_epi32(z[h],part,x);
            }
        }
        auto dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[0]),_mm512_set1_ps(scale[0]));
        for(int h=1;h<4;h++) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]),_mm512_set1_ps(scale[h]),dot);
        finish22(y+16*r,dot,t[r].scale);
    }
}
