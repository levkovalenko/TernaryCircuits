#include "common.hpp"
#include <fstream>
#include <string>
#include <unistd.h>
#include <sched.h>
// V20 positive-half recurrence, repeated for each of 16 independent octets.
static void arithmetic(int16_t *d,const int8_t *x) {
    for(int lane=0;lane<16;lane++,d+=3281,x+=8) {
        d[0]=0;
        for(int k=0,s=1;k<8;k++,s*=3) {
            int z=x[k];
            d[s]=z;
            for(int i=1;i<=s/2;i++) {
                d[s+i]=z+d[i]; d[s-i]=z-d[i];
            }
        }
    }
}
#define RUN(n) static void run##n(int16_t *d,const int8_t *x){table31<nodes##n,plan##n>(d,x,output##n);}
RUN(28)
RUN(29)
RUN(30)
RUN(31)
static double busy(){
    std::ifstream f("/proc/stat");
    std::string name,rest;
    while(f>>name && name!="cpu"+std::to_string(sched_getcpu())) std::getline(f,rest);
    long long u,n,s;
    f>>u>>n>>s;
    assert(f);
    return double(u+n+s)/sysconf(_SC_CLK_TCK);
}
static double wall(){
    timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
int main(){
    using Fn=void(*)(int16_t *,const int8_t *);
    const Fn fn[]={arithmetic,run28,run29,run30,run31};
    const char *names[]={"arith8","bdd","aig","xag","lut3"};
    std::mt19937 rng(31);
    alignas(64) int8_t x[256][128];
    alignas(64) int16_t d[3281*16],ref[3281*16];
    for(auto &row:x) for(auto &v:row) v=int(rng()%256)-128;
    for(auto &row:x) {
        arithmetic(ref,row);
        for(auto f:fn) {f(d,row); assert(!memcmp(ref,d,sizeof(d)));}
    }
    puts("round,position,name,tables,busy_s,wall_s,checksum");
    constexpr int n=32768;
    for(int r=0;r<5;r++) for(int p=0;p<5;p++) {
        int i=(p+2*r)%5;
        int64_t total=0;
        double b=busy(),t=wall();
        for(int j=0;j<n;j++){
            fn[i](d,x[j%256]);
            asm volatile("" ::: "memory");
            total+=d[(37*j)%(16*3281)];
        }
        t=wall()-t;
        b=busy()-b;
        printf("%d,%d,%s,%d,%.4f,%.9f,%lld\n",r,p,names[i],n,b,t,(long long)total);
        fflush(stdout);
    }
}
