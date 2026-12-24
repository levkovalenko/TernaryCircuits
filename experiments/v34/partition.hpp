// V34 keeps the V33 weight layout and its original radix-3 octet.
template<int N> static inline void full34(int16_t *d,const int8_t *x) {
    constexpr int n=N==2?9:N==3?27:243;
    int16_t *p=d+n/2;
    half22<N>(p,x);
    for(int i=1;i<=n/2;i++) p[-i]=-p[i];
    for(int i=n;i<((n+31)/32)*32;i++) d[i]=0;
}
static inline __m512i one34(const int16_t *t,__m512i i) {
    return _mm512_permutexvar_epi16(i,_mm512_load_si512(t));
}
static inline __m512i five34(const int16_t *t,__m512i i) {
    auto lo=_mm512_permutex2var_epi16(_mm512_load_si512(t),i,_mm512_load_si512(t+32));
    auto hi=_mm512_permutex2var_epi16(_mm512_load_si512(t+64),i,_mm512_load_si512(t+96));
    auto a=_mm512_permutex2var_epi16(_mm512_load_si512(t+128),i,_mm512_load_si512(t+160));
    auto b=_mm512_permutex2var_epi16(_mm512_load_si512(t+192),i,_mm512_load_si512(t+224));
    auto k=_mm512_test_epi16_mask(i,_mm512_set1_epi16(64));
    auto h=_mm512_test_epi16_mask(i,_mm512_set1_epi16(128));
    return _mm512_mask_blend_epi16(h,_mm512_mask_blend_epi16(k,lo,hi),_mm512_mask_blend_epi16(k,a,b));
}
template<bool Three> static inline void make34(int16_t *t,const int8_t *x){
    full34<3>(t,x);
    if constexpr(Three) {full34<3>(t+32,x+3);full34<2>(t+64,x+6);}
    else full34<5>(t+32,x+3);
}
template<bool Three> static inline __m512i part34(const int16_t *t,__m512i z){
    auto q=_mm512_srli_epi16(_mm512_mulhi_epu16(z,_mm512_set1_epi16(4855)),1);
    auto r=_mm512_sub_epi16(z,_mm512_mullo_epi16(q,_mm512_set1_epi16(27)));
    auto a=one34(t,r);
    if constexpr(!Three) return _mm512_add_epi16(a,five34(t+32,q));
    auto h=_mm512_srli_epi16(_mm512_mulhi_epu16(z,_mm512_set1_epi16(2877)),5);
    auto b=_mm512_sub_epi16(q,_mm512_mullo_epi16(h,_mm512_set1_epi16(27)));
    return _mm512_add_epi16(a,_mm512_add_epi16(one34(t+32,b),one34(t+64,h)));
}
template<bool Three> static inline __m512i sum34(const Dense22 *p,const int16_t *t,int h){
    auto a=load33(p[0].code[h]),b=load33(p[1].code[h]);
    auto s=_mm512_setzero_si512();
    #pragma GCC unroll 4
    for(int i=0;i<4;i++){
        auto z=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(a.v[i])),
                                  _mm512_cvtepi32_epi16(b.v[i]),1);
        s=_mm512_add_epi16(s,part34<Three>(t+i*(Three?96:288),z));
    }
    return s;
}
