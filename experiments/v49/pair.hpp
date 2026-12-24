#pragma once
// Each lane stores eight pairs of base-81 digits in 104 bits.
struct Pair49 {
    uint16_t scale[16];
    uint16_t word[6][32];
    uint8_t tail[32];
};
static_assert(sizeof(Pair49)==448);
static inline void encode49(Pair49 &t,int row,const uint8_t *u){
    for(int j=0;j<2;j++){
        int i=2*row+j;
        t.tail[i]=0;
        for(int p=0;p<2;p++){
            auto pair=[&](int k){
                auto digit=[&](int l){
                    auto v=u+4*(4*p+k)+2*j+l;
                    return v[0]+3*v[32]+9*v[64]+27*v[96];
                };
                return digit(0)+81*digit(1);
            };
            int z=pair(3);
            for(int k=0;k<3;k++) t.word[3*p+k][i]=pair(k)|(((z>>(3*k))&7)<<13);
            t.tail[i]|=(z>>9)<<(4*p);
        }
    }
}
static inline __m512i indices49(__m512i x){
    // b=floor(x/81), 0<=x<=6560. x+175*b=a+256*b fits in 16 bits.
    auto b=_mm512_srli_epi16(_mm512_mulhi_epu16(x,_mm512_set1_epi16(6473)),3);
    return _mm512_add_epi16(x,_mm512_mullo_epi16(b,_mm512_set1_epi16(175)));
}
static inline void expand49(const Pair49 &t,__m512i *w){
    auto lo=_mm512_load_si512(lut42.data),hi=_mm512_load_si512(lut42.data+64);
    auto tail=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)t.tail));
    #pragma GCC unroll 2
    for(int p=0;p<2;p++){
        auto last=_mm512_slli_epi16(_mm512_srli_epi16(tail,4*p)&_mm512_set1_epi16(15),9);
        #pragma GCC unroll 3
        for(int k=0;k<3;k++){
            auto v=_mm512_loadu_si512(t.word[3*p+k]);
            last|=_mm512_slli_epi16(_mm512_srli_epi16(v,13),3*k);
            auto x=v&_mm512_set1_epi16(8191);
            w[4*p+k]=_mm512_permutex2var_epi8(lo,indices49(x),hi);
        }
        w[4*p+3]=_mm512_permutex2var_epi8(lo,indices49(last),hi);
    }
}
