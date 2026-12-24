// Two 4-trit tables replace one 8-trit table. Keep the 13-bit weight
// stream unchanged. Padding makes each table exactly three ZMM vectors.
struct alignas(64) Small33 { int16_t v[96]; };
static inline void prepare33(Small33 &a,const int8_t *x) {
    auto p=a.v+40;
    half22<4>(p,x);
    for(int i=1;i<=40;i++) p[-i]=-p[i];
    for(int i=81;i<96;i++) a.v[i]=0;
}
static inline __m512i lookup33(const Small33 &a,__m512i id) {
    auto main=_mm512_permutex2var_epi16(_mm512_load_si512(a.v),id,_mm512_load_si512(a.v+32));
    auto high=_mm512_test_epi16_mask(id,_mm512_set1_epi16(64));
    return _mm512_mask_permutexvar_epi16(main,high,id,_mm512_load_si512(a.v+64));
}
static inline __m512i pair33(const Small33 *t,__m512i z) {
    auto q=_mm512_srli_epi16(_mm512_mulhi_epu16(z,_mm512_set1_epi16(6473)),3);
    auto r=_mm512_sub_epi16(z,_mm512_mullo_epi16(q,_mm512_set1_epi16(81)));
    return _mm512_add_epi16(lookup33(t[0],r),lookup33(t[1],q));
}
struct Codes33 { __m512i v[4]; };
static inline Codes33 load33(const uint8_t *p) {
    auto lo=_mm512_loadu_si512(p);
    auto hi=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p+64)));
    auto z=_mm_loadl_epi64((const __m128i *)(p+96));
    auto rem=_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(z,_mm_srli_epi16(z,4)))&splat22(15);
    hi|=_mm512_slli_epi32(rem,16);
    return {{lo&splat22(8191), _mm512_srli_epi32(lo,13)&splat22(8191),
        _mm512_srli_epi32(lo,26)|_mm512_slli_epi32(hi&splat22(127),6),_mm512_srli_epi32(hi,7)}};
}
static inline __m512i sum33(const Dense22 *p,const Small33 *t,int h) {
    auto a=load33(p[0].code[h]),b=load33(p[1].code[h]);
    auto s=_mm512_setzero_si512();
    #pragma GCC unroll 4
    for(int i=0;i<4;i++) {
        auto z=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(a.v[i])),
                                  _mm512_cvtepi32_epi16(b.v[i]),1);
        s=_mm512_add_epi16(s,pair33(t+2*i,z));
    }
    return s;
}
static __attribute__((noinline)) void group33(Part22 *parts,int count,const block_q8_0 *a,int g) {
    Small33 lut[4][8];
    for(int h=0;h<4;h++) for(int k=0;k<8;k++) prepare33(lut[h][k],a[h].qs+4*k);
    constexpr int width=32;
    for(int i=0;i<count;i++) {
        auto &mat=parts[i];
        GGML_ASSERT(mat.tiles%2==0);
        auto p=mat.w+size_t(g)*mat.tiles;
        for(int base=0;base<mat.tiles;base+=width) {
            alignas(64) __m512 dot[width];
            int n=std::min(width,mat.tiles-base);
            for(int h=0;h<4;h++) {
                auto d=_mm512_set1_ps(_cvtsh_ss(a[h].d));
                for(int r=0;r<n;r+=2) {
                    auto s=sum33(p+base+r,lut[h],h);
                    auto lo=_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s));
                    auto hi=_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s,1));
                    dot[r]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(lo),d,h?dot[r]:_mm512_setzero_ps());
                    dot[r+1]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(hi),d,h?dot[r+1]:_mm512_setzero_ps());
                }
            }
            for(int r=0;r<n;r++) finish22(mat.y+16*(base+r),dot[r],p[base+r].scale);
        }
    }
}
