#pragma once
struct Seven42 {
    uint16_t scale[16];
    uint8_t idx[7][64];
};
static_assert(sizeof(Seven42)==480);
static inline void encode42(Seven42 &d,int j,const uint8_t *u){
    for(int l=0;l<4;l++){
        auto index=[&](int k){
            const auto v=u+4*k+l;
            return v[0]+3*v[32]+9*v[64]+27*v[96];
        };
        int last=index(7);
        for(int k=0;k<7;k++) d.idx[k][4*j+l]=index(k)|(((last>>k)&1)<<7);
    }
}
struct Table42 {
    alignas(64) uint8_t data[128]{};
    constexpr Table42(){
        for(int i=0;i<81;i++) data[i]=(i%3)+4*(i/3%3)+16*(i/9%3)+64*(i/27);
    }
};
static constexpr Table42 lut42{};
static inline void expand42(const Seven42 &t,__m512i *w){
    auto lo=_mm512_load_si512(lut42.data),hi=_mm512_load_si512(lut42.data+64);
    auto top=_mm512_setzero_si512();
    #pragma GCC unroll 7
    for(int k=0;k<7;k++){
        auto v=_mm512_loadu_si512(t.idx[k]);
        // VPERMI2B ignores bit 7. Merge that bit into the eighth index.
        w[k]=_mm512_permutex2var_epi8(lo,v,hi);
        top|=_mm512_srli_epi16(v,7-k)&_mm512_set1_epi8(1<<k);
    }
    w[7]=_mm512_permutex2var_epi8(lo,top,hi);
}
