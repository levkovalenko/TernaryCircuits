#pragma once
// A=(a b;c d) is a pair of rows, K split into halves. B=(e f;g h)
// contains two tokens, each with a distinct scale applied after reduction.
template<bool Seven> static inline void pair44(const Joint43 *t,int nt,const block_q8_0 *x,
                                             const block_q8_0 *y,float *o,float *p){
    struct Pair {int16_t e[2],f[2],g[2],h[2];};
    Pair q[4][8];
    for(int l=0;l<4;l++) for(int k=0;k<8;k++) for(int j=0;j<2;j++){
        auto &v=q[l][k];
        v.e[j]=x[l].qs[2*k+j]; v.f[j]=y[l].qs[2*k+j];
        v.g[j]=x[l].qs[16+2*k+j]; v.h[j]=y[l].qs[16+2*k+j];
    }
    for(int r=0;r<nt;r+=2){
        __m512 o0=_mm512_setzero_ps(),o1=o0,p0=o0,p1=o0;
        for(int l=0;l<4;l++){
            __m512i s[7];
            for(auto &v:s) v=_mm512_setzero_si512();
            #pragma GCC unroll 1
            for(int k=0;k<8;k++){
                auto field=[&](int row,int side){
                    auto w=_mm512_loadu_si512(t[r+row].code[l][side]);
                    return _mm512_sub_epi16(_mm512_srl_epi16(w,_mm_cvtsi32_si128(2*k))&_mm512_set1_epi16(3),_mm512_set1_epi16(1));
                };
                auto a=field(0,0),b=field(0,1),c=field(1,0),d=field(1,1);
                auto load=[](const int16_t *v){return _mm512_broadcastd_epi32(_mm_loadu_si32(v));};
                auto &u=q[l][k];
                auto e=load(u.e),f=load(u.f),g=load(u.g),h=load(u.h);
                auto add=[](__m512i a,__m512i b){return _mm512_add_epi16(a,b);};
                auto sub=[](__m512i a,__m512i b){return _mm512_sub_epi16(a,b);};
                auto mac=[&](int i,__m512i a,__m512i b){s[i]=_mm512_add_epi32(s[i],_mm512_madd_epi16(a,b));};
                if constexpr(Seven){
                    mac(0,add(a,d),add(e,h));
                    mac(1,add(c,d),e);
                    mac(2,a,sub(f,h));
                    mac(3,d,sub(g,e));
                    mac(4,add(a,b),h);
                    mac(5,sub(c,a),add(e,f));
                    mac(6,sub(b,d),add(g,h));
                }else{
                    mac(0,a,e); mac(0,b,g); mac(1,a,f); mac(1,b,h);
                    mac(2,c,e); mac(2,d,g); mac(3,c,f); mac(3,d,h);
                }
            }
            __m512i z[4]={s[0],s[1],s[2],s[3]};
            if constexpr(Seven){
                // __m512i operator+ would carry between adjacent 32-bit outputs.
                z[0]=_mm512_add_epi32(_mm512_add_epi32(s[0],s[3]),_mm512_sub_epi32(s[6],s[4]));
                z[1]=_mm512_add_epi32(s[2],s[4]); z[2]=_mm512_add_epi32(s[1],s[3]);
                z[3]=_mm512_add_epi32(_mm512_sub_epi32(s[0],s[1]),_mm512_add_epi32(s[2],s[5]));
            }
            auto dx=_mm512_set1_ps(_cvtsh_ss(x[l].d)),dy=_mm512_set1_ps(_cvtsh_ss(y[l].d));
            o0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[0]),dx,o0);
            o1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[2]),dx,o1);
            p0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[1]),dy,p0);
            p1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[3]),dy,p1);
        }
        finish22(o+16*r,o0,t[r].scale);finish22(o+16*r+16,o1,t[r+1].scale);
        finish22(p+16*r,p0,t[r].scale);finish22(p+16*r+16,p1,t[r+1].scale);
    }
}
