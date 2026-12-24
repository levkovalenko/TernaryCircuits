// Each popcount is 0..32. In each u32 lane, the upper three bytes
// are zero. dpbusd thus applies one signed coefficient per lane.
// 0x80 contributes -128, including when input activations equal -128.
static inline __m512i weighted26(__m512i m,__m512i neg,__m512i bias,const uint32_t *bits) {
    __m512i acc[4]={bias,_mm512_setzero_si512(),_mm512_setzero_si512(),_mm512_setzero_si512()};
    #pragma GCC unroll 8
    for(int j=0;j<8;j++) {
        auto x=_mm512_set1_epi32(bits[j]);
        auto c=_mm512_popcnt_epi32(_mm512_ternarylogic_epi32(neg,m,x,0x78));
        acc[j%4]=_mm512_dpbusd_epi32(acc[j%4],c,_mm512_set1_epi32(1<<j));
    }
    return _mm512_add_epi32(_mm512_add_epi32(acc[0],acc[1]),_mm512_add_epi32(acc[2],acc[3]));
}
static void bit_run26(const Bit22 *t,int nt,const block_q8_0 *a,float *y) {
    uint32_t bits[4][8];
    for(int h=0;h<4;h++) {
        auto x=_mm256_loadu_si256((const __m256i *)a[h].qs);
        for(int i=7;i>=0;i--) {
            bits[h][i]=_mm256_movemask_epi8(x);
            x=_mm256_add_epi8(x,x);
        }
    }
    for(int r=0;r<nt;r++) {
        auto v=_mm512_setzero_ps();
        for(int h=0;h<4;h++) {
            auto m=_mm512_loadu_si512(t[r].mask[h]);
            auto neg=_mm512_loadu_si512(t[r].neg[h]);
            auto bias=t[r].bias[h]==255?_mm512_popcnt_epi32(neg):_mm512_set1_epi32(t[r].bias[h]);
            auto dot=weighted26(m,neg,bias,bits[h]);
            v=_mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),_mm512_set1_ps(_cvtsh_ss(a[h].d)),v);
        }
        finish22(y+16*r,v,t[r].scale);
    }
}
