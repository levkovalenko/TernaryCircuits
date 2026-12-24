#include "common.hpp"
int main(){
    std::mt19937 rng(31);
    alignas(64) int8_t x[128];
    alignas(64) int16_t y[16*3281],ref[16*3281];
    for(int trial=0;trial<65;trial++){
        for(int j=0;j<16;j++) for(int i=0;i<8;i++)
            x[j*8+i]=trial<16?(((16*trial+j)>>i&1)?-1:0):trial==16?-128:trial==17?127:int(rng()%256)-128;
        for(int j=0;j<16;j++) for(int t=0;t<=3280;t++) {
            int sum=0;
            for(int i=0,v=t+3280;i<8;i++,v/=3) sum+=(v%3-1)*x[j*8+i];
            ref[3281*j+t]=sum;
        }
        #define CHECK(n) table31<nodes##n,plan##n>(y,x,output##n); assert(!memcmp(y,ref,sizeof(y)));
        CHECK(28)
        CHECK(29)
        CHECK(30)
        CHECK(31)
    }
    puts("4 plans x 65 batches x 16 octets x 3281 values match scalar reference");
}
