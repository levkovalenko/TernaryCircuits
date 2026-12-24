// One 16-row tile serves N tokens. Keep the four independent Q8 scales
// and the exact reduction order of planes(). Each mask now feeds N dots.
template<int N>
static inline void multi25(const Tile *t,int nt,const block_q8_0 *a,int stride,float **y) {
    int bias[N][4];
    float scale[N][4];
    for(int b=0;b<N;b++) for(int h=0;h<4;h++) {
        const auto &x=a[b*stride+h];
        const int f=1<<(2*h);
        bias[b][h]=-f*std::accumulate(x.qs,x.qs+32,0);
        scale[b][h]=_cvtsh_ss(x.d)/f;
    }
    for(int r=0;r<nt;r++) {
        __m512i z[N][4];
        for(int b=0;b<N;b++) for(int h=0;h<4;h++) z[b][h]=_mm512_set1_epi32(bias[b][h]);
        #pragma GCC unroll 1
        for(int k=0;k<8;k++) {
            auto v=_mm512_loadu_si512(t[r].code+64*k);
            #pragma GCC unroll 4
            for(int h=0;h<4;h++) {
                auto w=v&_mm512_set1_epi8(3<<(2*h));
                #pragma GCC unroll 5
                for(int b=0;b<N;b++) {
                    auto x=_mm512_broadcastd_epi32(_mm_loadu_si32(a[b*stride+h].qs+4*k));
                    z[b][h]=_mm512_dpbusd_epi32(z[b][h],w,x);
                }
            }
        }
        for(int b=0;b<N;b++) {
            auto dot=_mm512_mul_ps(_mm512_cvtepi32_ps(z[b][0]),_mm512_set1_ps(scale[b][0]));
            for(int h=1;h<4;h++) dot=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[b][h]),
                _mm512_set1_ps(scale[b][h]),dot);
            finish22(y[b]+16*r,dot,t[r].scale);
        }
    }
}
