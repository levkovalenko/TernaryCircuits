#pragma once
// Four octets per byte lane, 13 bits each. One octet spans two V17
// columns: (a0,a1,a2,c0) and (b0,b1,b2,c1), across four Q8 scales.
struct Hybrid39 {
    uint16_t scale[16];
    uint8_t y[4][64],a[2][64],tail[32];
};
static_assert(sizeof(Hybrid39)==448);
static inline void encode39(Hybrid39 &t,int r,const uint8_t *u){
    for(int l=0;l<4;l++){
        int i=4*r+l,s=0;
        for(int p=0;p<4;p++){
            auto v=u+8*p+l;
            int a=v[0]+3*v[32]+9*v[64];
            int b=v[4]+3*v[36]+9*v[68];
            int c=v[96]+3*v[100];
            t.y[p][i]=9*b+c;
            if(p<2) t.a[p][i]=a;
            else{
                t.a[p-2][i]|=(a&7)<<5;
                s|=(a>>3)<<(2*(p-2));
            }
        }
        if(i<32) t.tail[i]=s;
        else t.tail[i-32]|=s<<4;
    }
}
struct Tables39 {
    alignas(64) uint8_t abc[64]{},c0[64]{},c1[64]{};
    constexpr Tables39(){
        for(int i=0;i<64;i++){
            int t=i%32;
            abc[i]=t%3+4*(t/3%3)+16*(t/9);
            for(int c=0;c<9;c++) if(57*c/16<=t && t<=(57*c+26)/16){
                c0[i]=64*(c%3);
                c1[i]=64*(c/3);
            }
        }
    }
};
static constexpr Tables39 lut39{};
struct Columns39 {__m512i lo,hi;};
static inline Columns39 decode39(__m512i a,__m512i y){
    // Separate even and odd byte products, avoiding cross-byte carries.
    auto e=_mm512_maddubs_epi16(y,_mm512_set1_epi16(57));
    auto o=_mm512_maddubs_epi16(y,_mm512_set1_epi16(57<<8));
    auto b=_mm512_mask_blend_epi8(0xaaaaaaaaaaaaaaaaULL,_mm512_srli_epi16(e,9),_mm512_srli_epi16(o,1));
    auto j=_mm512_mask_blend_epi8(0xaaaaaaaaaaaaaaaaULL,_mm512_srli_epi16(e,4),_mm512_slli_epi16(o,4));
    auto trip=_mm512_load_si512(lut39.abc);
    return {_mm512_permutexvar_epi8(a,trip)|_mm512_permutexvar_epi8(j,_mm512_load_si512(lut39.c0)),
            _mm512_permutexvar_epi8(b,trip)|_mm512_permutexvar_epi8(j,_mm512_load_si512(lut39.c1))};
}
static inline void expand39(const Hybrid39 &t,__m512i *w){
    auto nib=_mm256_loadu_si256((const __m256i *)t.tail);
    auto tail=_mm512_inserti64x4(_mm512_castsi256_si512(nib),_mm256_srli_epi16(nib,4),1);
    #pragma GCC unroll 4
    for(int p=0;p<4;p++){
        auto a=_mm512_loadu_si512(t.a[p%2]);
        if(p>=2) a=(_mm512_srli_epi16(a,5)&_mm512_set1_epi8(7))|
                     (_mm512_slli_epi16(tail,p==2?3:1)&_mm512_set1_epi8(24));
        auto pair=decode39(a,_mm512_loadu_si512(t.y[p]));
        w[2*p]=pair.lo; w[2*p+1]=pair.hi;
    }
}
template<int N> static inline void hybrid39(const Hybrid39 *t,int nt,const block_q8_0 *a,int stride,float **y){
    int bias[N][4]; float scale[N][4];
    for(int b=0;b<N;b++) for(int h=0;h<4;h++){
        const auto &x=a[b*stride+h];
        const int f=1<<(2*h);
        bias[b][h]=-f*std::accumulate(x.qs,x.qs+32,0);
        scale[b][h]=_cvtsh_ss(x.d)/f;
    }
    for(int r=0;r<nt;r++){
        __m512i w[8];
        expand39(t[r],w);
        #pragma GCC unroll 1
        for(int b=0;b<N;b++){
            __m512i z[4];
            for(int h=0;h<4;h++) z[h]=_mm512_set1_epi32(bias[b][h]);
            #pragma GCC unroll 8
            for(int k=0;k<8;k++){
                #pragma GCC unroll 4
                for(int h=0;h<4;h++){
                    auto x=_mm512_broadcastd_epi32(_mm_loadu_si32(a[b*stride+h].qs+4*k));
                    z[h]=_mm512_dpbusd_epi32(z[h],w[k]&_mm512_set1_epi8(3<<(2*h)),x);
                }
            }
            auto dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[0]),_mm512_set1_ps(scale[b][0]));
            for(int h=1;h<4;h++) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[h]),_mm512_set1_ps(scale[b][h]),dot);
            finish22(y[b]+16*r,dot,t[r].scale);
        }
    }
}
