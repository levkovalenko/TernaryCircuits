#include <immintrin.h>
#include <cstdint>
#include <cstring>
// Materialize the real-valued linear map in bounded row panels.
extern "C" uint64_t expand(const uint8_t *src,float *out,int n){
    uint64_t nnz=0;
    for(int k=0;k<n;k++,src+=28,out+=128){
        uint16_t s;
        memcpy(&s,src+26,2);
        float scale=_cvtsh_ss(s);
        uint8_t u[128];
        for(int j=0,p=1;j<5;j++,p*=3){
            for(int i=0;i<16;i++) u[j*16+i]=(uint8_t(src[i]*p)*3)>>8;
            for(int i=0;i<8;i++) u[80+j*8+i]=(uint8_t(src[16+i]*p)*3)>>8;
            if(j<4) for(int i=0;i<2;i++) u[120+j*2+i]=(uint8_t(src[24+i]*p)*3)>>8;
        }
        for(int i=0;i<128;i++){
            out[i]=scale*(int(u[i])-1);
            nnz+=u[i]!=1;
        }
    }
    return nnz;
}
