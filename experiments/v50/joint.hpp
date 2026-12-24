#pragma once
// Each pair of trits selects one of four signed sums, or contributes zero.
// Add 1 to each coefficient for VPDPBUSD. 0x55 is the all-zero pattern.
struct Lookup50 {
    alignas(64) uint8_t table[2][128]{};
    constexpr Lookup50(){
        for(int i=0;i<81;i++) for(int p=0;p<2;p++){
            int u=p?i/9:i%9;
            int a=u%3-1,b=u/3-1;
            int axis=!b?0:!a?1:a==b?2:3;
            table[p][i]=85+(a?a:b)*(1<<(2*axis));
        }
    }
};
static constexpr Lookup50 table50{};
struct Pair50 { Seven42 part[2]; };
static_assert(sizeof(Pair50)==960);

static inline void encode50(Pair50 &t,int row,const uint8_t *a,const uint8_t *b){
    for(int p=0;p<2;p++){
        uint8_t col[128];
        for(int k=0;k<32;k++){
            col[k]=a[64*p+k]; col[k+32]=b[64*p+k];
            col[k+64]=a[64*p+32+k]; col[k+96]=b[64*p+32+k];
        }
        encode42(t.part[p],row,col);
    }
}
static inline void common50(const Pair50 *t,int nt,const block_q8_0 *q,float *ya,float *yb){
    int bias[4]; float s[4];
    for(int h=0;h<4;h++){
        bias[h]=-std::accumulate(q[h].qs,q[h].qs+32,0);
        s[h]=_cvtsh_ss(q[h].d);
    }
    for(int r=0;r<nt;r++){
        __m512 da{},db{};
        #pragma GCC unroll 2
        for(int p=0;p<2;p++){
            auto &w=t[r].part[p];
            __m512i index[8];
            index[7]=_mm512_setzero_si512();
            #pragma GCC unroll 7
            for(int k=0;k<7;k++){
                index[k]=_mm512_loadu_si512(w.idx[k]);
                index[7]|=_mm512_srli_epi16(index[k],7-k)&_mm512_set1_epi8(1<<k);
            }
            #pragma GCC unroll 2
            for(int j=0;j<2;j++){
                int h=2*p+j;
                __m512i z[4];
                for(int l=0;l<4;l++) z[l]=_mm512_set1_epi32(bias[h]*(1<<(2*l)));
                auto lo=_mm512_load_si512(table50.table[j]);
                auto hi=_mm512_load_si512(table50.table[j]+64);
                #pragma GCC unroll 8
                for(int k=0;k<8;k++){
                    auto mask=_mm512_permutex2var_epi8(lo,index[k],hi);
                    auto x=_mm512_broadcastd_epi32(_mm_loadu_si32(q[h].qs+4*k));
                    #pragma GCC unroll 4
                    for(int l=0;l<4;l++){
                        z[l]=_mm512_dpbusd_epi32(z[l],mask&_mm512_set1_epi8(3<<(2*l)),x);
                    }
                }
                auto same=_mm512_srai_epi32(z[2],4);
                auto opposite=_mm512_srai_epi32(z[3],6);
                auto a=_mm512_add_epi32(z[0],_mm512_add_epi32(same,opposite));
                auto b=_mm512_add_epi32(_mm512_srai_epi32(z[1],2),_mm512_sub_epi32(same,opposite));
                auto scale=_mm512_set1_ps(s[h]);
                da=h?_mm512_fmadd_ps(_mm512_cvtepi32_ps(a),scale,da):_mm512_mul_ps(_mm512_cvtepi32_ps(a),scale);
                db=h?_mm512_fmadd_ps(_mm512_cvtepi32_ps(b),scale,db):_mm512_mul_ps(_mm512_cvtepi32_ps(b),scale);
            }
        }
        finish22(ya+16*r,da,t[r].part[0].scale);
        finish22(yb+16*r,db,t[r].part[1].scale);
    }
}
