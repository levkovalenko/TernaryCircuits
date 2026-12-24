#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstring>
#include <random>
#include <cstdio>
#include <vector>
#include <cassert>
#define TC17_KERNEL_TEST
#include "tc17.hpp"
using namespace tc17;
#include <fstream>
#include <string>
#include <sched.h>
#include <unistd.h>
#include <time.h>
#include "control.hpp"
static double active(){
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
    assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec+1e-9*t.tv_nsec;
}
int main(int argc,char **argv){
    assert(argc==2 || (argc==3 && !strcmp(argv[2],"long")));
    const int loops=argc==3?8:1;
    constexpr int m=17408,k=40,nt=m/16;
    std::vector<uint8_t> data(m*k*28);
    std::ifstream f(argv[1],std::ios::binary);
    f.read((char *)data.data(),data.size());
    assert(f && f.peek()==EOF);
    std::vector<Tile> v17(nt*k);
    std::vector<Dense22> d(nt*k),old(nt*k);
    std::vector<Packed35> p(nt*k/2);
    for(int r=0;r<m;r++) for(int g=0;g<k;g++) {
        const auto src=data.data()+28*(r*k+g);
        int i=g*nt+r/16,j=r%16;
        d[i].scale[j]=old[i].scale[j]=v17[i].scale[j]=p[i/2].scale[r%32]=get(src+26);
        uint8_t u[128];
        unpack(src,u);
        for(int h=0;h<4;h++) {
            encode22(d[i],u+h*32,j,h,true);
            encode_old35(old[i],u+h*32,j,h);
            encode35(p[i/2].code[h],r%32,u+h*32);
        }
        for(int l=0;l<32;l++) v17[i].code[64*(l/4)+4*j+l%4]=u[l]+4*u[l+32]+16*u[l+64]+64*u[l+96];
    }
    const char *names[]={"vnni17","split33","radix34","wide34","natural323","old35","fast35","direct35"};
    using Fn=void(*)(Part22 *,int,const block_q8_0 *,int);
    const Fn fn[]={nullptr,group33,group34<true>,group34<false>,control323<true>,
                   group35<false,true>,group35<false>,group35<true>};
    std::mt19937 rng(35);
    constexpr int repeats=24;
    block_q8_0 x[repeats][4*k];
    for(auto &row:x) for(auto &a:row) {
        a.d=_cvtss_sh((1+rng()%100)*0.0001f,0);
        for(auto &v:a.qs) v=int(rng()%256)-128;
    }
    std::vector<float> out(m),ref(m);
    auto run=[&](int i,int j){
        std::fill(out.begin(),out.end(),0.f);
        Part22 part={i==5?old.data():i>=6?reinterpret_cast<const Dense22 *>(p.data()):d.data(),out.data(),nt};
        for(int g=0;g<k;g++) {
            if(i==0) planes(v17.data()+g*nt,x[j]+4*g,out.data(),0,nt);
            else fn[i](&part,1,x[j]+4*g,g);
        }
    };
    for(int j=0;j<repeats;j++) {
        run(0,j);
        ref=out;
        for(int i=1;i<8;i++){
            run(i,j);
            assert(!memcmp(ref.data(),out.data(),m*sizeof(float)));
        }
    }
    puts("round,position,name,repeats,busy_s,wall_s,checksum");
    for(int r=0;r<8;r++) for(int s=0;s<8;s++){
        int i=(s+r*3)%8;
        double b=active(),t=wall(),chk=0;
        for(int cycle=0;cycle<loops;cycle++) for(int j=0;j<repeats;j++) {
            run(i,j);
            asm volatile("" ::: "memory");
            chk+=out[(137*j)%m];
        }
        t=wall()-t;
        b=active()-b;
        printf("%d,%d,%s,%d,%.4f,%.9f,%.12g\n",r,s,names[i],loops*repeats,b,t,chk);
        fflush(stdout);
    }
}
