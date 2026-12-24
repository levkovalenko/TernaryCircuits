// z = a + 27*y, y = c + 9*b. a,b in [0,26], c in [0,8].
// Store a in 5 bits, y in 8. For the 3+2+3 variant 57*y = 512*b + b + 57*c.
// The low five bits after a shift of four select one of nine duplicated entries.
static inline int field35(int z) { return z%27+32*(z/27); }
static inline void make35(int16_t *t,const int8_t *x){
    full34<3>(t,x);
    full34<3>(t+32,x+5);
    int16_t small[32];
    full34<2>(small,x+3);
    std::fill(t+64,t+96,0);
    for(int c=0;c<9;c++) for(int k=57*c/16;k<=(57*c+26)/16;k++) t[64+k]=small[c];
}
static inline __m512i part35(const int16_t *t,__m512i a,__m512i y){
    auto p=_mm512_mullo_epi16(y,_mm512_set1_epi16(57));
    auto b=_mm512_srli_epi16(p,9);
    auto c=_mm512_srli_epi16(p,4);
    return _mm512_add_epi16(one34(t,a),_mm512_add_epi16(one34(t+32,b),one34(t+64,c)));
}
// 32 rows, 128 columns. The 4 symbols per row and Q8 subdot
// consume 128 bytes of y, 64 of packed a and 16 of tails.
struct Packed35 {
    uint16_t scale[32];
    struct Codes { uint8_t y[4][32]; uint16_t a[32]; uint8_t tail[16]; } code[4];
};
static_assert(sizeof(Packed35)==896 && sizeof(Packed35::Codes)==208);
static inline void encode35(Packed35::Codes &d,int j,const uint8_t *u) {
    unsigned short s=0;
    for(int i=0;i<4;i++) {
        int z=tag<8>(u+8*i);
        d.y[i][j]=uint8_t(z/27);
        int a=z%27;
        if(i<3) s|=a<<(5*i);
        else {
            s|=(a>>4)<<15;
            if(j<16) d.tail[j]=a&15;
            else d.tail[j-16]|=(a&15)<<4;
        }
    }
    d.a[j]=s;
}
template<bool Direct> static inline __m512i sum35(const Packed35::Codes &d,const int16_t *t) {
    auto lo=_mm512_loadu_si512(d.a);
    auto x=_mm_loadu_si128((const __m128i *)d.tail);
    auto tail=_mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_srli_epi16(x,4),x));
    auto last=(tail&_mm512_set1_epi16(15))|(_mm512_srli_epi16(lo,11)&_mm512_set1_epi16(16));
    auto sum=_mm512_setzero_si512();
    #pragma GCC unroll 4
    for(int i=0;i<4;i++){
        auto a=i==3?last:_mm512_srli_epi16(lo,5*i);
        auto y=_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)d.y[i]));
        auto tab=t+(Direct?288:96)*i;
        auto s=Direct?_mm512_add_epi16(one34(tab,a),five34(tab+32,y)):part35(tab,a,y);
        sum=_mm512_add_epi16(sum,s);
    }
    return sum;
}
// Same logical fields with the original 16-row layout for isolating the effect of packing.
static inline __m512i old35(const Dense22 *p,const int16_t *t,int h){
    auto a=load33(p[0].code[h]),b=load33(p[1].code[h]);
    auto s=_mm512_setzero_si512();
    #pragma GCC unroll 4
    for(int i=0;i<4;i++){
        auto z=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(a.v[i])),
                                  _mm512_cvtepi32_epi16(b.v[i]),1);
        s=_mm512_add_epi16(s,part35(t+96*i,z,_mm512_srli_epi16(z,5)));
    }
    return s;
}
static inline void encode_old35(Dense22 &tile,const uint8_t *u,int j,int h){
    uint64_t z=0;
    for(int k=3;k>=0;k--) z=(z<<13)|field35(tag<8>(u+8*k));
    auto p=tile.code[h];
    uint32_t low=z;
    memcpy(p+4*j,&low,4);
    put(p+64+2*j,z>>32);
    if(j<8) p[96+j]=uint8_t(z>>48);
    else p[88+j]|=uint8_t((z>>48)<<4);
}
