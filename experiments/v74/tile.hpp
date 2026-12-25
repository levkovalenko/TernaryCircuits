#pragma once
struct Tile74 {
    uint32_t first[6][16];
    uint16_t low6[16];
    uint8_t low7[16];
};
static_assert(sizeof(Tile74)==432);
static void pack74(Tile74 &tile,int row,const uint8_t *u,int id){
    uint32_t w[8];
    for(int k=7;k>=0;k--){
        int x[4];
        for(int j=0;j<4;j++){
            auto p=u+4*k+j;
            x[j]=p[0]+3*p[32]+9*p[64]+27*p[96];
        }
        w[k]=x[0]+81*x[1]+6565*(x[2]+81*x[3]+6561*(id%3));
        id/=3;
        assert(w[k]<(1u<<27));
    }
    assert(!id);
    uint32_t extra=(w[6]>>16)|((w[7]>>8)<<11);
    for(int k=0;k<6;k++) tile.first[k][row]=w[k]|(((extra>>(5*k))&31)<<27);
    tile.low6[row]=w[6];
    tile.low7[row]=w[7];
}
struct Lookup74 {
    alignas(64) uint8_t data[128]{};
    constexpr Lookup74(){
        for(int i=0;i<81;i++) data[i]=(i%3)+4*(i/3%3)+16*(i/9%3)+64*(i/27);
    }
};
static constexpr Lookup74 lut74{};
// x=lo+6565*hi. Recover hi with two 32x32 -> 64 vector products.
static inline __m512i quotient74(__m512i x){
    auto m=_mm512_set1_epi32(654222);
    auto even=_mm512_mul_epu32(x,m);
    auto odd=_mm512_mul_epu32(_mm512_srli_epi64(x,32),m);
    return _mm512_mask_blend_epi32(0xaaaa,_mm512_srli_epi64(even,32),odd);
}
static __attribute__((noinline)) void vector74(const Tile74 *t,int nt,const uint16_t *dict,const block_q8_0 *q,float *y){
    int bias[4]; float scale[4];
    for(int h=0;h<4;h++){
        int f=1<<(2*h);
        bias[h]=-f*std::accumulate(q[h].qs,q[h].qs+32,0);
        scale[h]=_cvtsh_ss(q[h].d)/f;
    }
    auto lo=_mm512_load_si512(lut74.data),hi=_mm512_load_si512(lut74.data+64);
    for(int r=0;r<nt;r++){
        __m512i z[4];
        for(int h=0;h<4;h++) z[h]=_mm512_set1_epi32(bias[h]);
        auto id=_mm512_setzero_si512(),extra=id;
        #pragma GCC unroll 8
        for(int k=0;k<8;k++){
            __m512i x;
            if(k<6){
                auto v=_mm512_loadu_si512(t[r].first[k]);
                extra|=_mm512_slli_epi32(_mm512_srli_epi32(v,27),5*k);
                x=v&_mm512_set1_epi32((1<<27)-1);
            }else if(k==6){
                x=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)t[r].low6))|
                  _mm512_slli_epi32(extra&_mm512_set1_epi32(2047),16);
            }else{
                x=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)t[r].low7))|
                  _mm512_slli_epi32(_mm512_srli_epi32(extra,11),8);
            }
            auto b=quotient74(x);
            auto e=_mm512_srli_epi16(_mm512_mulhi_epu16(b,_mm512_set1_epi16(20457)),11);
            id=_mm512_add_epi32(_mm512_mullo_epi32(id,_mm512_set1_epi32(3)),e);
            auto pairs=_mm512_add_epi32(x,_mm512_mullo_epi32(b,_mm512_set1_epi32(65536-6565)));
            pairs=_mm512_sub_epi32(pairs,_mm512_slli_epi32(_mm512_mullo_epi32(e,_mm512_set1_epi32(6561)),16));
            auto second=_mm512_srli_epi16(_mm512_mulhi_epu16(pairs,_mm512_set1_epi16(6473)),3);
            auto idx=_mm512_add_epi16(pairs,_mm512_mullo_epi16(second,_mm512_set1_epi16(175)));
            auto w=_mm512_permutex2var_epi8(lo,idx,hi);
            #pragma GCC unroll 4
            for(int h=0;h<4;h++){
                auto a=_mm512_broadcastd_epi32(_mm_loadu_si32(q[h].qs+4*k));
                z[h]=_mm512_dpbusd_epi32(z[h],w&_mm512_set1_epi8(3<<(2*h)),a);
            }
        }
        auto dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[0]),_mm512_set1_ps(scale[0]));
        for(int h=1;h<4;h++) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]),_mm512_set1_ps(scale[h]),dot);
        // Dictionary count precedes entry 0. Read [previous, current] in bounds.
        auto s=_mm512_srli_epi32(_mm512_i32gather_epi32(id,dict,2),16);
        auto d=_mm512_cvtph_ps(_mm512_cvtepi32_epi16(s));
        _mm512_storeu_ps(y+16*r,_mm512_fmadd_ps(dot,d,_mm512_loadu_ps(y+16*r)));
    }
}
