// Generated assembly consumes the bit planes of 16 int8 octets in parallel.
// Tables are arranged [octet][symbol], as in v22, signed int16.
static inline __m256i signed31(const uint8_t *buf,int lit) {
    unsigned id=lit<0?~lit:lit;
    auto x=_mm_load_si128((const __m128i *)(buf+16*id));
    return _mm256_cvtepi8_epi16(_mm_xor_si128(x,_mm_set1_epi8(lit<0?-1:0)));
}
static inline __m256i decode31(const uint8_t *buf,const int16_t *row) {
    auto lo=_mm256_add_epi16(signed31(buf,row[0]),_mm256_slli_epi16(signed31(buf,row[1]),1));
    auto hi=_mm256_add_epi16(signed31(buf,row[2]),_mm256_slli_epi16(signed31(buf,row[3]),1));
    return _mm256_add_epi16(_mm256_set1_epi16(row[4]),_mm256_add_epi16(lo,_mm256_slli_epi16(hi,2)));
}
static inline void transpose31(__m256i *v,int16_t *dst) {
    __m256i a[16],b[16];
    for(int i=0;i<16;i+=2) {
        a[i]=_mm256_unpacklo_epi16(v[i],v[i+1]);
        a[i+1]=_mm256_unpackhi_epi16(v[i],v[i+1]);
    }
    for(int i=0;i<16;i+=4) for(int j=0;j<2;j++) {
        b[i+2*j]=_mm256_unpacklo_epi32(a[i+j],a[i+2+j]);
        b[i+2*j+1]=_mm256_unpackhi_epi32(a[i+j],a[i+2+j]);
    }
    for(int i=0;i<16;i+=8) for(int j=0;j<4;j++) {
        a[i+2*j]=_mm256_unpacklo_epi64(b[i+j],b[i+4+j]);
        a[i+2*j+1]=_mm256_unpackhi_epi64(b[i+j],b[i+4+j]);
    }
    for(int j=0;j<8;j++) {
        _mm256_storeu_si256((__m256i *)(dst+3281*j),_mm256_permute2x128_si256(a[j],a[j+8],0x20));
        _mm256_storeu_si256((__m256i *)(dst+3281*(j+8)),_mm256_permute2x128_si256(a[j],a[j+8],0x31));
    }
}
template<int Nodes,void (*Plan)(uint8_t *)>
static void table31(int16_t *dst,const int8_t *x,const int16_t (*roots)[5]) {
    alignas(64) uint8_t buf[Nodes*16];
    memset(buf,0,16);
    for(int i=0;i<8;i++) for(int j=0;j<16;j++) buf[16*(i+1)+j]=x[8*j+i];
    Plan(buf);
    for(int j=0;j<3280;j+=16) {
        __m256i v[16];
        for(int i=0;i<16;i++) v[i]=decode31(buf,roots[i+j]);
        transpose31(v,dst+j);
    }
    alignas(32) int16_t last[16];
    _mm256_store_si256((__m256i *)last,decode31(buf,roots[3280]));
    for(int i=0;i<16;i++) dst[i*3281+3280]=last[i];
}
