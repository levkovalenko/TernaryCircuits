#include "chunks.hpp"
static void recycle32(int16_t *dst,const int8_t *x) {
    alignas(64) uint8_t buf[16*slots32];
    memset(buf,0,16);
    for(int i=0;i<8;i++) for(int j=0;j<16;j++) buf[16*(i+1)+j]=x[8*j+i];
    for(int j=0;j<3280;j+=16) {
        chunks[j/16](buf);
        __m256i v[16];
        for(int i=0;i<16;i++) v[i]=decode31(buf,mapped32[i+j]);
        transpose31(v,dst+j);
    }
    chunks[205](buf);
    alignas(32) int16_t last[16];
    _mm256_store_si256((__m256i *)last,decode31(buf,mapped32[3280]));
    for(int i=0;i<16;i++) dst[i*3281+3280]=last[i];
}
