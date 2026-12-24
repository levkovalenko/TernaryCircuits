#include "circuit38.hpp"
// Each SIMD lane is one input triple, for all 16 octets at once.
static inline void prepare38(int16_t (*lut)[384],const block_q8_0 *a){
    alignas(64) int16_t xyz[3][32],transpose[27][32];
    for(int q=0;q<16;q++){
        auto v=a[q/4].qs+8*(q%4);
        for(int i=0;i<3;i++){
            xyz[i][2*q]=v[i];
            xyz[i][2*q+1]=v[5+i];
        }
        auto small=lut[q/4]+96*(q%4)+64;
        int16_t c[32];
        full34<2>(c,v+3);
        std::fill(small,small+32,0);
        for(int j=0;j<9;j++) for(int k=57*j/16;k<=(57*j+26)/16;k++) small[k]=c[j];
    }
    circuit38(transpose,_mm512_load_si512(xyz[0]),_mm512_load_si512(xyz[1]),_mm512_load_si512(xyz[2]));
    for(int j=0;j<32;j++){
        auto t=lut[j/8]+96*((j/2)%4)+32*(j%2);
        for(int k=0;k<27;k++) t[k]=transpose[k][j];
        std::fill(t+27,t+32,0);
    }
}
