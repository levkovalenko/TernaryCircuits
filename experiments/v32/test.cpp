#include "common.hpp"
#include "stream.hpp"
#include "recycle.hpp"
int main(){
    std::mt19937 rng(32);
    alignas(64) int8_t x[128];
    alignas(64) int16_t got[16*3281],ref[16*3281];
    for(int trial=0;trial<128;trial++) {
        for(int j=0;j<16;j++) for(int k=0;k<8;k++)
            x[8*j+k]=trial<16?(((16*trial+j)>>k&1)?-1:0):trial==16?-128:trial==17?127:int(rng()%256)-128;
        stream32(got,x);
        alignas(64) int16_t small[16*3281];
        recycle32(small,x);
        table31<nodes31,plan31>(ref,x,output31);
        for(int j=0;j<16;j++) for(int t=0;t<=3280;t++) {
            int s=0;
            for(int i=0,n=t+3280;i<8;i++,n/=3) s+=(n%3-1)*x[j*8+i];
            assert(got[j*3281+t]==s && ref[j*3281+t]==s && small[j*3281+t]==s);
        }
    }
    puts("V31 and both V32 schedules match 6719488 scalar values");
}
