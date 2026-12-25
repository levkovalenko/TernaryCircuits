#include <cstdint>
#include <cstring>
// Evaluate 32-coordinate integer rays with exact integer cross products.
static bool proportional(const int8_t *a,const int8_t *b){
    int i=0;
    while(i<32 && !a[i] && !b[i]) ++i;
    if(i==32) return true;
    if(!a[i] || !b[i]) return false;
    for(int k=i+1;k<32;k++) if(int(a[i])*b[k]!=int(b[i])*a[k]) return false;
    return true;
}
extern "C" void matches(const int8_t *data,int groups,int history,uint64_t *totals){
    int stride=groups*136;
    for(int t=1;t<64;t++){
        const auto *v=data+stride*t;
        bool whole=false;
        for(int p=t-1;p>=0 && t-p<=history;p--)
            if(!memcmp(v,data+p*stride,stride)){whole=true;break;}
        totals[0]+=whole;
        for(int g=0;g<groups;g++){
            auto a=v+136*g;
            bool block=false;
            int rays=0;
            for(int p=t-1;p>=0 && t-p<=history;p--){
                auto b=data+p*stride+136*g;
                if(!memcmp(a,b,136)){block=true;rays=15;break;}
                for(int h=0;h<4;h++) if(!(rays&(1<<h)) &&
                    proportional(a+34*h+2,b+34*h+2)) rays|=1<<h;
            }
            totals[1]+=block;
            totals[2]+=__builtin_popcount(rays);
            totals[3]+=(rays==15);
        }
    }
}
