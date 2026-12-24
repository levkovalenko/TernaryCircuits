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
#include <iostream>
#include <fstream>
#include <set>
#include <sched.h>
#include <unistd.h>
#include <sys/resource.h>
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
    assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec+1e-9*t.tv_nsec;
}
static long faults(){
    rusage r;
    assert(getrusage(RUSAGE_THREAD,&r)==0);
    return r.ru_majflt;
}
template<int N> static void product(int k,const void *w,int m,int ng,const block_q8_0 *q,float **y){
    for(int b=0;b<N;b++) std::fill_n(y[b],m,0.f);
    int nt=m/16;
    for(int g=0;g<ng;g++){
        if(k==39) hybrid39<N>(static_cast<const Hybrid39 *>(w)+g*nt,nt,q+4*g,4*ng,y);
        else if constexpr(N==1) planes(static_cast<const Tile *>(w)+g*nt,q+4*g,y[0],0,nt);
        else multi25<N>(static_cast<const Tile *>(w)+g*nt,nt,q+4*g,4*ng,y);
    }
}
int main(){
    constexpr int m=17408,ng=40,n=16;
    std::vector<uint8_t> data(size_t(m)*ng*28);
    std::ifstream f("../v4/gate.bin",std::ios::binary);
    f.read((char *)data.data(),data.size());
    assert(f && f.peek()==EOF);
    std::vector<Tile> a(m*ng/16);
    std::vector<Hybrid39> b(m*ng/16);
    pack39(a.data(),data.data(),m,ng,BLOCK25);
    pack39(b.data(),data.data(),m,ng,HYBRID39);
    std::mt19937 rng(41);
    std::vector<block_q8_0> q(n*4*ng);
    for(auto &x:q){
        x.d=_cvtss_sh((1+rng()%80)*0.0001f,0);
        for(auto &v:x.qs) v=int(rng()%256)-128;
    }
    std::vector<float> out(n*m),ref;
    float *y[n];
    for(int i=0;i<n;i++){
        y[i]=out.data()+i*m;
        product<1>(25,a.data(),m,ng,q.data()+i*ng*4,y+i);
    }
    ref=out;
    using Fn=decltype(&product<1>);
    Fn funcs[]={product<1>,product<2>,product<4>,product<5>,product<8>,product<16>};
    int sizes[]={1,2,4,5,8,16};
    puts("kernel,block,round,position,repeats,busy_s,wall_s,majflt");
    for(int r=-1;r<6;r++) for(int p=0;p<12;p++){
        int id=(p+5*(r+1))%12,k=id<6?25:39,j=id%6,bs=sizes[j];
        const void *w=id<6?(const void *)a.data():(const void *)b.data();
        int rep=r<0?1:(64+bs-1)/bs;
        auto major=faults();
        double begin=busy(),t=wall();
        for(int i=0;i<rep;i++) funcs[j](k,w,m,ng,q.data(),y);
        t=wall()-t;
        double cpu=busy()-begin;
        assert(!memcmp(ref.data(),out.data(),bs*m*sizeof(float)));
        if(r>=0){
            printf("%d,%d,%d,%d,%d,%.4f,%.9f,%ld\n",k,bs,r,p,rep,cpu,t,faults()-major);
            fflush(stdout);
        }
    }
}
