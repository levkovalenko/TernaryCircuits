// 16 octets in parallel. Each byte carries all eight bit planes.
// For a negative literal, add its complement and increment the correction.
struct State32 { __m128i p,q,r,s; int bias; };
template<int Level,bool Neg>
static inline State32 extend32(const State32 &a,__m128i x) {
    auto lo=_mm_xor_si128(a.p,x);
    if constexpr(Neg) lo=_mm_xor_si128(lo,_mm_set1_epi8(-1));
    // prev ^ (old_lower & ~new_lower) = truth table 0xb4.
    auto b=_mm_ternarylogic_epi32(a.q,a.p,lo,0xb4);
    auto c=Level>=3?_mm_ternarylogic_epi32(a.r,a.q,b,0xb4):_mm_setzero_si128();
    auto d=Level==7?_mm_ternarylogic_epi32(a.s,a.r,c,0xb4):_mm_setzero_si128();
    return {lo,b,c,d,a.bias+int(Neg)};
}
struct Sink32 {
    int16_t *dst;
    int pos=0;
    __m256i tmp[16];
    template<int K> inline void push(const State32 &a) {
        auto z=_mm256_cvtepi8_epi16(a.p);
        if constexpr(K>=2) z=_mm256_add_epi16(z,_mm256_slli_epi16(_mm256_cvtepi8_epi16(a.q),1));
        if constexpr(K>=4) z=_mm256_add_epi16(z,_mm256_slli_epi16(_mm256_cvtepi8_epi16(a.r),2));
        if constexpr(K==8) z=_mm256_add_epi16(z,_mm256_slli_epi16(_mm256_cvtepi8_epi16(a.s),3));
        tmp[pos++]=_mm256_add_epi16(z,_mm256_set1_epi16(a.bias));
        if(pos==16) flush();
    }
    __attribute__((noinline)) void flush() {
        transpose31(tmp,dst);
        dst+=16;
        pos=0;
    }
};
// Start at the highest nonzero trit, whose sign is positive. Descending
// remaining positions, the negative, zero and positive subtrees are
// consecutive in the balanced ternary dictionary. Reuse a on the zero edge.
template<int K,int Left>
static inline void walk32(const __m128i *in,State32 a,Sink32 &out) {
    if constexpr(Left==0) out.push<K>(a);
    else {
        const auto x=in[Left-1];
        walk32<K+1,Left-1>(in,extend32<K,true>(a,x),out);
        walk32<K,Left-1>(in,a,out);
        walk32<K+1,Left-1>(in,extend32<K,false>(a,x),out);
    }
}
template<int Top> static inline void start32(const __m128i *in,Sink32 &out) {
    if constexpr(Top>0) start32<Top-1>(in,out);
    auto z=_mm_setzero_si128();
    walk32<1,Top>(in,{in[Top],z,z,z,0},out);
}
static __attribute__((noinline)) void stream32(int16_t *dst,const int8_t *x) {
    alignas(16) int8_t transposed[8][16];
    __m128i in[8];
    for(int i=0;i<8;i++) {
        for(int j=0;j<16;j++) transposed[i][j]=x[j*8+i];
        in[i]=_mm_load_si128((const __m128i *)transposed[i]);
    }
    Sink32 out{dst,0,{}};
    out.pos=1; // the zero address is already zero
    start32<7>(in,out);
    alignas(32) int16_t last[16];
    _mm256_store_si256((__m256i *)last,out.tmp[0]);
    for(int j=0;j<16;j++) out.dst[j*3281]=last[j];
}
