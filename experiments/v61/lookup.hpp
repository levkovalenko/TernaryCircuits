#ifndef TC_LOOKUP61_HPP
#define TC_LOOKUP61_HPP
struct alignas(64) Patterns {
    uint8_t ab[128][2]{},cd[128][2]{};
    uint8_t lo[64]{},hi[64]{};
    constexpr Patterns(){
        for(int i=0;i<128;i++){
            ab[i][0]=i%3; ab[i][1]=i/3%3;
            cd[i][0]=i/9%3; cd[i][1]=i/27%3;
        }
        for(int i=0;i<64;i++){lo[i]=2*i; hi[i]=2*i+1;}
    }
};
static constexpr Patterns patterns{};
struct Lut {__m512i l0,l1,h0,h1;};

static inline Lut build61(const int8_t *q){
    const auto ab=_mm512_set1_epi16(get((const uint8_t*)q));
    const auto cd=_mm512_set1_epi16(get((const uint8_t*)q+2));
    const auto base=_mm512_set1_epi16(-int(q[0])-q[1]-q[2]-q[3]);
    __m512i t[4];
    #pragma GCC unroll 4
    for(int j=0;j<4;j++){
        auto v=_mm512_maddubs_epi16(_mm512_load_si512(patterns.ab+32*j),ab);
        auto u=_mm512_maddubs_epi16(_mm512_load_si512(patterns.cd+32*j),cd);
        t[j]=_mm512_add_epi16(base,_mm512_add_epi16(u,v));
    }
    const auto l=_mm512_load_si512(patterns.lo),h=_mm512_load_si512(patterns.hi);
    return {_mm512_permutex2var_epi8(t[0],l,t[1]),_mm512_permutex2var_epi8(t[2],l,t[3]),
            _mm512_permutex2var_epi8(t[0],h,t[1]),_mm512_permutex2var_epi8(t[2],h,t[3])};
}
template<bool Packed> struct Block61{
    uint16_t scale[64];
    uint8_t index[4][Packed?7:8][64];
};
static_assert(sizeof(Block61<true>)==1920 && sizeof(Block61<false>)==2176);
template<bool Packed> static void encode61(Block61<Packed>&tile,int row,const uint8_t *u,uint16_t d){
    tile.scale[row]=d;
    // Unpacklo/hi operate within each 16-byte lane.
    int idx=16*((row%32)/8)+8*(row/32)+row%8;
    for(int h=0;h<4;h++){
        const auto p=u+h*32;
        int last=tag<4>(p+28);
        for(int j=0;j<(Packed?7:8);j++)
            tile.index[h][j][idx]=tag<4>(p+4*j)|(Packed?(((last>>j)&1)<<7):0);
    }
}
template<bool Packed> static inline void dot61(const Block61<Packed> &tile,int h,const Lut *t,__m512i *s){
    __m512i low=_mm512_setzero_si512(),high=low,last=low;
    #pragma GCC unroll 8
    for(int j=0;j<8;j++){
        __m512i id;
        if(Packed && j==7) id=last;
        else {
            id=_mm512_loadu_si512(tile.index[h][j]);
            if(Packed) last|=_mm512_srli_epi16(id,7-j)&_mm512_set1_epi8(1<<j);
        }
        auto l=_mm512_permutex2var_epi8(t[j].l0,id,t[j].l1);
        auto r=_mm512_permutex2var_epi8(t[j].h0,id,t[j].h1);
        low=_mm512_add_epi16(low,_mm512_unpacklo_epi8(l,r));
        high=_mm512_add_epi16(high,_mm512_unpackhi_epi8(l,r));
    }
    s[0]=low; s[1]=high;
}
template<bool Packed> static __attribute__((noinline)) void group61(const Block61<Packed> *blocks,int n,
                                                                    const block_q8_0 *q,float *y){
    alignas(64) Lut tables[4][8];
    for(int h=0;h<4;h++) for(int j=0;j<8;j++) tables[h][j]=build61(q[h].qs+4*j);
    for(int i=0;i<n;i++){
        __m512 acc[4];
        #pragma GCC unroll 1
        for(int h=0;h<4;h++){
            __m512i s[2];
            dot61(blocks[i],h,tables[h],s);
            auto d=_mm512_set1_ps(_cvtsh_ss(q[h].d));
            for(int j=0;j<4;j++){
                auto a=j%2?_mm512_extracti64x4_epi64(s[j/2],1):_mm512_castsi512_si256(s[j/2]);
                auto v=_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(a));
                acc[j]=h?_mm512_fmadd_ps(v,d,acc[j]):_mm512_mul_ps(v,d);
            }
        }
        for(int j=0;j<4;j++) finish22(y+i*64+j*16,acc[j],blocks[i].scale+j*16);
    }
}
#endif
