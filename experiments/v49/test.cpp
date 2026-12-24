#include "../v46/common.hpp"
namespace tc17 {
#ifndef TC_PAIR49
#include "../v46/wide.hpp"
#include "fused.hpp"
#include "all49.hpp"
#endif
}
int main(){
    alignas(64) uint16_t a[32],b[32];
    for(int i=0;i<6561;i+=32){
        for(int j=0;j<32;j++) a[j]=(i+j)%6561;
        _mm512_store_si512(b,indices49(_mm512_load_si512(a)));
        for(int j=0;j<32;j++) assert(b[j]==(a[j]%81)+256*(a[j]/81));
    }
    std::mt19937 rng(49);
    for(int r=0;r<4096;r++){
        Pair49 t{};
        Seven42 ref{};
        for(int row=0;row<16;row++){
            uint8_t u[128];
            for(auto &v:u) v=r<3?r:rng()%3;
            encode49(t,row,u); encode42(ref,row,u);
        }
        __m512i x[8],y[8];
        expand49(t,x); expand42(ref,y);
        assert(!memcmp(x,y,sizeof(x)));
    }
    puts("6561 exact quotients, 4096 exact tiles, 448 bytes/tile");
}
