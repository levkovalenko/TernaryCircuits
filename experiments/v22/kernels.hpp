// Included in namespace tc17 in the standalone CPU benchmark.
struct Dense22 { uint16_t scale[16]; uint8_t code[4][104]; };
struct Bit22 { uint16_t scale[16]; uint32_t mask[4][16],neg[4][16]; uint8_t bias[4]; };
static_assert(sizeof(Dense22)==448 && sizeof(Bit22)==548);
static inline bool big22(Mode kind,int rows,int h) {
    return rows!=5120 && kind!=C20 && (kind!=C21 || h==0);
}
static inline void encode22(Dense22 & tile,const uint8_t * u,int j,int h,bool big) {
    uint64_t z=0;
    if(big) for(int k=3;k>=0;--k) z=(z<<13)|tag<8>(u+8*k);
    else z=(uint64_t(tag<6>(u+26))<<42)|(uint64_t(tag<13>(u+13))<<21)|tag<13>(u);
    uint8_t * p=tile.code[h];
    uint32_t low=z;
    memcpy(p+4*j,&low,4);
    put(p+64+2*j,z>>32);
    if(j<8) p[96+j]=uint8_t(z>>48);
    else p[88+j]|=uint8_t((z>>48)<<4);
}
static inline void bit_encode22(Bit22 & tile,const uint8_t * u,int j,int h) {
    uint32_t m=0,n=0;
    for(int k=0;k<32;++k) {
        m|=uint32_t(u[k]!=1)<<k;
        n|=uint32_t(u[k]==0)<<k;
    }
    tile.mask[h][j]=m;
    tile.neg[h][j]=n;
    if(j!=15) return;
    int a=0,b=32;
    for(int i=0;i<16;++i) {
        a=std::max(a,__builtin_popcount(tile.neg[h][i]));
        b=std::min(b,32-__builtin_popcount(tile.neg[h][i]^tile.mask[h][i]));
    }
    int bias=a>b?255:std::clamp(16,a,b);
    tile.bias[h]=bias;
    if(bias!=255) for(int i=0;i<16;++i) {
        auto & v=tile.neg[h][i];
        uint32_t zero=~tile.mask[h][i];
        for(int count=bias-__builtin_popcount(v);count>0;--count) {
            v|=zero&-zero;
            zero&=zero-1;
        }
    }
}
static inline void finish22(float * y,__m512 v,const uint16_t * d) {
    auto scale=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)d));
    _mm512_storeu_ps(y,_mm512_fmadd_ps(v,scale,_mm512_loadu_ps(y)));
}
static void bit_run22(const Bit22 * t,int nt,const block_q8_0 * a,float * y) {
    uint32_t bits[4][8];
    for(int h=0;h<4;++h) {
        auto x=_mm256_loadu_si256((const __m256i *)a[h].qs);
        for(int i=7;i>=0;--i) {
            bits[h][i]=_mm256_movemask_epi8(x);
            x=_mm256_add_epi8(x,x);
        }
    }
    for(int r=0;r<nt;++r) {
        auto v=_mm512_setzero_ps();
        for(int h=0;h<4;++h) {
            auto m=_mm512_loadu_si512(t[r].mask[h]);
            auto n=_mm512_loadu_si512(t[r].neg[h]);
            auto dot=t[r].bias[h]==255?_mm512_popcnt_epi32(n):_mm512_set1_epi32(t[r].bias[h]);
            #pragma GCC unroll 8
            for(int j=0;j<8;++j) {
                auto k=_mm512_popcnt_epi32((m&_mm512_set1_epi32(bits[h][j]))^n);
                auto z=_mm512_sllv_epi32(k,_mm512_set1_epi32(j));
                dot=j==7?_mm512_sub_epi32(dot,z):_mm512_add_epi32(dot,z);
            }
            v=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),_mm512_set1_ps(_cvtsh_ss(a[h].d)),v);
        }
        finish22(y+16*r,v,t[r].scale);
    }
}
// Output is the positive half of the balanced-ternary address space.
template<int K> static inline void half22(int16_t * dst,const int8_t * x) {
    dst[0]=0;
    for(int k=0,d=1;k<K;++k,d*=3) {
        int a=x[k];
        dst[d]=a;
        for(int i=1;i<=d/2;++i) {
            dst[d+i]=a+dst[i];
            dst[d-i]=a-dst[i];
        }
    }
}
static constexpr int entries22(bool big) {return big?13124:3283;}
template<bool Packed> static constexpr int bytes22(bool big) {
    return (entries22(big)*(Packed?11:16)+7)/8;
}
template<bool Packed,bool Big> static void make22(uint8_t * dst,const int8_t * x) {
    // When compressed, build one segment at a time in a separate scratch area.
    alignas(64) int16_t tmp[Big?3281:1094];
    uint32_t buf=0;
    int used=0;
    for(int j=0;j<(Big?4:5);++j) {
        int k=Big?8:6+(j&1), n=k==8?3281:k==7?1094:365;
        auto * t=Packed?tmp:reinterpret_cast<int16_t *>(dst);
        if(k==8) half22<8>(t,x);
        else if(k==7) half22<7>(t,x);
        else half22<6>(t,x);
        x+=k;
        if constexpr(Packed) {
            for(int i=0;i<n;++i) {
                buf|=uint32_t(t[i]&2047)<<used;
                used+=11;
                *dst++=uint8_t(buf); buf>>=8; used-=8;
                if(used>=8) { *dst++=uint8_t(buf); buf>>=8; used-=8; }
            }
        } else dst+=2*n;
    }
    if(used) *dst=uint8_t(buf);
}
static inline __m512i splat22(int x){return _mm512_set1_epi32(x);}
template<bool Packed> static inline __m512i read22(const uint8_t * t,__m512i z,int n,int off) {
    auto dir=_mm512_sub_epi32(z,splat22(n-1));
    auto idx=_mm512_add_epi32(_mm512_abs_epi32(dir),splat22(off));
    __m512i val;
    if constexpr(Packed) {
        auto bit=_mm512_mullo_epi32(idx,splat22(11));
        auto data=_mm512_i32gather_epi32(_mm512_srli_epi32(bit,3),t,1);
        auto u=_mm512_srlv_epi32(data,bit&splat22(7));
        val=_mm512_srai_epi32(_mm512_slli_epi32(u,21),21);
    } else {
        auto data=_mm512_i32gather_epi32(idx,t,2);
        val=_mm512_srai_epi32(_mm512_slli_epi32(data,16),16);
    }
    auto sign=_mm512_srai_epi32(dir,31);
    return _mm512_sub_epi32(val^sign,sign);
}
template<bool Packed,bool Big> static inline __m512i sum22(const uint8_t * p,const uint8_t * t) {
    auto add=[](__m512i x,__m512i y){return _mm512_add_epi32(x,y);};
    auto lo=_mm512_loadu_si512(p);
    auto hi=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p+64)));
    auto z=_mm_loadl_epi64((const __m128i *)(p+96));
    auto rem=_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(z,_mm_srli_epi16(z,4)))&splat22(15);
    hi|=_mm512_slli_epi32(rem,16);
    if constexpr(Big) {
        auto a=lo&splat22(8191), b=_mm512_srli_epi32(lo,13)&splat22(8191);
        auto c=_mm512_srli_epi32(lo,26)|_mm512_slli_epi32(hi&splat22(127),6);
        auto d=_mm512_srli_epi32(hi,7);
        return add(add(read22<Packed>(t,a,3281,0),read22<Packed>(t,b,3281,3281)),
                   add(read22<Packed>(t,c,3281,6562),read22<Packed>(t,d,3281,9843)));
    } else {
        auto a=lo&splat22(2097151);
        auto b=_mm512_srli_epi32(lo,21)|_mm512_slli_epi32(hi&splat22(1023),11);
        auto c=_mm512_srli_epi32(hi,10);
        auto div729=[](__m512i v) {
            return _mm512_cvttps_epi32(_mm512_div_ps(_mm512_cvtepi32_ps(v),_mm512_set1_ps(729.0f)));
        };
        auto u=div729(a),v=div729(b);
        auto low=[](__m512i x,__m512i q){return _mm512_sub_epi32(x,_mm512_mullo_epi32(q,splat22(729)));};
        return add(add(add(read22<Packed>(t,low(a,u),365,0),read22<Packed>(t,u,1094,365)),
                       add(read22<Packed>(t,low(b,v),365,1459),read22<Packed>(t,v,1094,1824))),
                   read22<Packed>(t,c,365,2918));
    }
}
struct Part22 {const Dense22 * w; float * y; int tiles;};
template<bool Packed,int BigCount> static void group22(Part22 * parts,int count,const block_q8_0 * a,int g) {
    constexpr int size=BigCount*bytes22<Packed>(true)+(4-BigCount)*bytes22<Packed>(false);
    alignas(64) uint8_t data[size+4]; // four readable guard bytes for 32-bit gathers
    memset(data+size,0,4);
    uint8_t * t=data;
    for(int h=0;h<4;++h) {
        if(h<BigCount) make22<Packed,true>(t,a[h].qs);
        else make22<Packed,false>(t,a[h].qs);
        t+=bytes22<Packed>(h<BigCount);
    }
    for(int i=0;i<count;++i) {
        auto p=parts[i].w+size_t(g)*parts[i].tiles;
        for(int r=0;r<parts[i].tiles;++r) {
            __m512 v=_mm512_setzero_ps();
            const uint8_t * table=data;
            #pragma GCC unroll 4
            for(int h=0;h<4;++h) {
                __m512i s=h<BigCount?sum22<Packed,true>(p[r].code[h],table):
                                       sum22<Packed,false>(p[r].code[h],table);
                v=_mm512_fmadd_ps(_mm512_cvtepi32_ps(s),_mm512_set1_ps(_cvtsh_ss(a[h].d)),v);
                table+=bytes22<Packed>(h<BigCount);
            }
            finish22(parts[i].y+16*r,v,p[r].scale);
        }
    }
}
