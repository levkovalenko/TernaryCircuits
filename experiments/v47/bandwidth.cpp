#include "../v46/common.hpp"
namespace tc17 {
#include "single.hpp"
}
// Same data and loop count, different addresses. No traffic from model state.
static constexpr size_t nt=320, groups=30, tiles=nt*groups, copies=1302;
static_assert(sizeof(Seven42)*tiles*copies==5999616000ULL);
static volatile int sink;
static __attribute__((noinline)) int scan(const Seven42 *t){
    const char *p=reinterpret_cast<const char *>(t);
    __m512i sums[8]{};
    for(size_t i=0;i<sizeof(Seven42)*tiles;i+=512){
        #pragma GCC unroll 8
        for(int j=0;j<8;j++) sums[j]=_mm512_add_epi32(sums[j],_mm512_loadu_si512(p+i+j*64));
    }
    for(int j=1;j<8;j++) sums[0]=_mm512_add_epi32(sums[0],sums[j]);
    return _mm512_reduce_or_epi32(sums[0]);
}
int main(){
    std::mt19937 rng(470);
    std::vector<Seven42> all(tiles*copies);
    Seven42 *t=all.data();
    for(size_t i=0;i<tiles;i++){
        for(int j=0;j<16;j++){
            uint8_t u[128];
            for(auto &d:u) d=rng()%3;
            encode42(t[i],j,u);
            t[i].scale[j]=_cvtss_sh((1+rng()%80)*0.0001f,0);
        }
    }
    for(size_t i=1;i<copies;i++) std::copy_n(t,tiles,t+i*tiles);
    block_q8_0 q[groups*4];
    for(auto &x:q){
        x.d=_cvtss_sh((1+rng()%80)*0.0001f,0);
        for(auto &b:x.qs) b=int(rng()%256)-128;
    }
    std::vector<float> out(nt*16),ref;
    float *y=out.data();
    const char *tags[]={"scan","base","streamF","fused"};
    puts("kernel,segments,round,position,busy_s,wall_s,majflt");
    for(int r=-1;r<5;r++) for(int p=0;p<8;p++){
        int id=(p*3+5*(r+1))%8,k=id/2;
        long m=faults();
        double begin=busy(),start=wall();
        for(size_t j=0;j<copies;j++){
            auto s=t+(id%2?j:0)*tiles;
            if(k==0) sink=scan(s);
            else{
                std::fill(out.begin(),out.end(),0.f);
                for(size_t g=0;g<groups;g++){
                    if(k==1) seven42<1>(s+g*nt,nt,q+g*4,4*groups,&y);
                    if(k==2) single47<0,true,true>(s+g*nt,nt,q+g*4,y);
                    if(k==3) single47<0,true,false>(s+g*nt,nt,q+g*4,y);
                }
            }
            asm volatile("" ::: "memory");
        }
        double elapsed=wall()-start,cpu=busy()-begin;
        if(k){
            if(ref.empty()) ref=out;
            assert(!memcmp(ref.data(),out.data(),out.size()*sizeof(float)));
        }
        if(r>=0){
            printf("%s,%zu,%d,%d,%.4f,%.9f,%ld\n",tags[k],id%2?copies:size_t(1),r,p,cpu,elapsed,faults()-m);
            fflush(stdout);
        }
    }
}
