#pragma once
// One 32-bit lane represents 16 weights of one row in the same Q8 subdot.
// Its two 16-bit halves hold even and odd columns; V44 reuses this layout.
struct Joint43 { uint16_t scale[16]; uint32_t code[4][2][16]; };
static_assert(sizeof(Joint43)==544);
static inline void encode43(Joint43 &t,int j,const uint8_t *u){
    for(int h=0;h<4;h++) for(int k=0;k<2;k++){
        uint32_t v=0;
        for(int i=0;i<16;i++)
            v|=uint32_t(u[32*h+16*k+i])<<((i%2)*16+2*(i/2));
        t.code[h][k][j]=v;
    }
}
struct Input43 {uint32_t q[4]; bool prefix;};
static inline Input43 mix43(const int8_t *x,bool allow){
    Input43 v{};
    v.prefix=allow;
    for(int j=0;j<4;j++){
        auto p=x+8*(j%2)+j/2;
        for(int i=0;i<3;i++){
            int d=4*int(p[2*i])-int(p[2*i+2]);
            v.prefix &= d>=-128 && d<=127;
            v.q[i]|=uint32_t(uint8_t(d))<<(8*j);
        }
        v.q[3]|=uint32_t(uint8_t(p[6]))<<(8*j);
    }
    if(!v.prefix){
        for(int i=0;i<3;i++){
            v.q[i]=0;
            for(int j=0;j<4;j++) v.q[i]|=uint32_t(uint8_t(x[8*(j%2)+j/2+2*i]))<<(8*j);
        }
    }
    return v;
}
template<bool Prefix> static inline __m512i dot43(__m512i v,const uint32_t *x){
    __m512i z[4];
    #pragma GCC unroll 4
    for(int i=0;i<4;i++){
        int mask=Prefix?(4<<(2*i))-1:3<<(2*i);
        z[i]=_mm512_dpbusd_epi32(_mm512_setzero_si512(),v&_mm512_set1_epi8(mask),_mm512_set1_epi32(x[i]));
    }
    if constexpr(Prefix)
        return _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(z[3],z[2]),
            _mm512_add_epi32(_mm512_slli_epi32(z[1],2),_mm512_slli_epi32(z[0],4))),6);
    return _mm512_add_epi32(_mm512_add_epi32(z[0],_mm512_srai_epi32(z[1],2)),
            _mm512_add_epi32(_mm512_srai_epi32(z[2],4),_mm512_srai_epi32(z[3],6)));
}
template<bool Allow> static inline int joint43(const Joint43 *t,int nt,const block_q8_0 *a,float *y){
    Input43 x[4][2];
    int bias[4],hits=0;
    for(int h=0;h<4;h++){
        bias[h]=-std::accumulate(a[h].qs,a[h].qs+32,0);
        for(int k=0;k<2;k++){
            x[h][k]=mix43(a[h].qs+16*k,Allow);
            hits+=x[h][k].prefix;
        }
    }
    for(int r=0;r<nt;r++){
        auto f=_mm512_setzero_ps();
        for(int h=0;h<4;h++){
            auto z=_mm512_set1_epi32(bias[h]);
            for(int k=0;k<2;k++){
                auto v=_mm512_loadu_si512(t[r].code[h][k]);
                auto &b=x[h][k];
                auto d=Allow && b.prefix ? dot43<true>(v,b.q):dot43<false>(v,b.q);
                z=_mm512_add_epi32(z,d);
            }
            f=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z),_mm512_set1_ps(_cvtsh_ss(a[h].d)),f);
        }
        finish22(y+16*r,f,t[r].scale);
    }
    return hits;
}
