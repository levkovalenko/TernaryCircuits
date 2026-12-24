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
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::set<std::pair<int,int>> seen;
    std::string name;
    int rows,ng;
    long long offset,nnz;
    std::mt19937 rng(40);
    puts("matrix,rows,groups,route,round,position,repeats,busy_s,wall_s,majflt");
    while(std::cin>>name>>rows>>ng>>offset>>nnz){
        if(!seen.emplace(rows,ng).second) continue;
        size_t blocks=size_t(rows)*ng;
        std::vector<uint8_t> data(blocks*28);
        f.seekg(offset); f.read((char *)data.data(),data.size());
        assert(f);
        // Keep one copy per format. Routes 0/1 and 2/3 share weights.
        std::vector<Tile> v17(blocks/16);
        std::vector<Packed35> v35(blocks/32);
        std::vector<Hybrid39> v39(blocks/16);
        void *w[]={v17.data(),v17.data(),v35.data(),v35.data(),v39.data()};
        for(int i:{0,2,4}) pack39(w[i],data.data(),rows,ng,Route39(i));
        std::vector<block_q8_0> q(11*4*ng);
        for(auto &x:q){
            x.d=_cvtss_sh((1+rng()%80)*0.0001f,0);
            for(auto &b:x.qs) b=int(rng()%256)-128;
        }
        int pre=name=="output.weight"?1:5;
        std::vector<float> out(rows*(pre+6)),ref;
        float *y[11];
        for(int i=0;i<pre+6;i++) y[i]=out.data()+rows*i;
        auto run=[&](int i){
            if(pre==5) route39<5>(Route39(i),w[i],rows,ng,q.data(),y);
            for(int j=pre==5?5:0;j<pre+6;j++)
                route39<1>(Route39(i),w[i],rows,ng,q.data()+j*4*ng,y+j);
            asm volatile("" ::: "memory");
        };
        run(0); ref=out;
        for(int i=1;i<5;i++){
            run(i);
            assert(!memcmp(ref.data(),out.data(),out.size()*sizeof(float)));
        }
        int rep=std::max(1,int(3500000000LL/(blocks*128*(pre+6))));
        for(int r=0;r<5;r++) for(int p=0;p<5;p++){
            int i=(p+2*r)%5;
            long m=faults();
            double a=busy(),t=wall();
            for(int j=0;j<rep;j++) run(i);
            t=wall()-t;
            a=busy()-a;
            printf("%s,%d,%d,%d,%d,%d,%d,%.4f,%.9f,%ld\n",name.c_str(),rows,ng,i,r,p,rep,a,t,faults()-m);
            fflush(stdout);
        }
    }
    assert(seen.size()==8);
}
