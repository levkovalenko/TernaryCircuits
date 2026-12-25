#include "../v46/common.hpp"
int main(){
    std::mt19937 rng(62);
    for(int rep=0;rep<256;rep++){
        Seven42 ref[4]{};
        Block61<true> p{};
        Block61<false> f{};
        for(int r=0;r<64;r++){
            uint8_t u[128];
            for(auto &x:u) x=rep<3?rep:rng()%3;
            auto d=_cvtss_sh((rng()%100+1)*0.0001f,0);
            encode61(p,r,u,d); encode61(f,r,u,d);
            encode42(ref[r/16],r%16,u);
            ref[r/16].scale[r%16]=d;
        }
        block_q8_0 q[128];
        for(auto &v:q){
            for(auto &x:v.qs) x=int(rng()%256)-128;
            v.d=_cvtss_sh((rng()%80+1)*0.0001f,0);
        }
        float a[32][64]{},b[32][64]{},c[32][64]{};
        float *y[32],*z[32],*t[32];
        for(int j=0;j<32;j++){ y[j]=a[j]; z[j]=b[j]; t[j]=c[j]; }
        seven42<32>(ref,4,q,4,y);
        product62<true>(&p,64,1,q,z,32);
        product62<false>(&f,64,1,q,t,32);
        assert(!memcmp(a,b,sizeof(a)) && !memcmp(a,c,sizeof(a)));
        for(int n:{1,16}){
            product62<true>(&p,64,1,q,z,n);
            product62<false>(&f,64,1,q,t,n);
            assert(!memcmp(a,b,sizeof(a)) && !memcmp(a,c,sizeof(a)));
        }
    }
    puts("256 tiles x 2 formats x batches 1/16/32 match V42");
}
