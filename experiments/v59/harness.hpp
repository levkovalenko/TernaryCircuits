#pragma once
#include "../v46/common.hpp"
namespace tc17 {
#include "wide.hpp"
#include "fused.hpp"
}
#include <type_traits>
#include <array>
using namespace std;
constexpr int panels=321, steps=64;
struct Group {
    uint8_t bytes[64][28];
};
struct Values {
    block_q8_0 q[steps][4];
};
struct Block59 {
    Seven42 rows[4];
};
struct alignas(64) Result {
    float y[steps][64];
};
static_assert(sizeof(Values)==64*4*34 && sizeof(Block59)==1920);
static vector<Group> weights(panels);
static vector<Values> trace(panels);
static vector<Block59> tiles(panels);
static vector<Result> golden(panels),output(panels);
static void load(const string &name,void *p,size_t n){
    ifstream f(name,ios::binary);
    f.read((char*)p,n);
    assert(f && f.peek()==EOF);
}
static void init(const string &dir){
    load(dir+"/weights",weights.data(),panels*sizeof(Group));
    load(dir+"/inputs",trace.data(),panels*sizeof(Values));
    for(int i=0;i<panels;i++) for(int row=0;row<64;row++){
        const auto a=weights[i].bytes[row];
        uint8_t u[128];
        unpack(a,u);
        auto &t=tiles[i].rows[row/16];
        encode42(t,row%16,u);
        t.scale[row%16]=get(a+26);
    }
}
template<int B> static void baseline(int i,int b,float **y){
    auto q=&trace[i].q[b][0];
    if constexpr(B==1) seven42<1>(tiles[i].rows,4,q,4,y);
    else fused46<2>(tiles[i].rows,4,q,4,y,32);
}
static void validate(){
    for(int i=0;i<panels;i++) for(int t=0;t<steps;t++)
        for(int r=0;r<64;r++){
            uint8_t u[128];
            auto a=weights[i].bytes[r];
            unpack(a,u);
            float accum=0;
            for(int h=0;h<4;h++){
                auto &q=trace[i].q[t][h];
                int dot=0;
                for(int j=0;j<32;j++) dot+=(int(u[h*32+j])-1)*int(q.qs[j]);
                accum=std::fma(float(dot),_cvtsh_ss(q.d),accum);
            }
            float val=std::fma(accum,_cvtsh_ss(get(a+26)),0.f);
            assert(isfinite(val) && val==output[i].y[t][r]);
        }
    golden=output;
}
static void check(){
    for(int i=0;i<panels;i++) if(memcmp(&output[i],&golden[i],sizeof(Result))){
        fprintf(stderr,"mismatch at panel %d\n",i);
        abort();
    }
}
template<int B,class F> static void sweep(F fn){
    for(int b=0;b<steps;b+=B) for(int i=0;i<panels;i++){
        float *y[B];
        memset(output[i].y[b],0,B*64*sizeof(float));
        for(int j=0;j<B;j++) y[j]=output[i].y[b+j];
        fn(i,b,y);
    }
    asm volatile("" ::: "memory");
}
template<int B,class F> static void measure(const vector<string> &names,F run){
    int n=names.size();
    vector<int> reps(n);
    for(int k=0;k<n;k++){
        auto t=wall();
        run(k);
        t=wall()-t;
        check();
        reps[k]=max(1,min(250,int(ceil(0.15/t))));
    }
    for(int r=0;r<2*n;r++) for(int p=0;p<n;p++){
        int k=(r+(r<n?p:n-1-p))%n;
        long before=faults();
        double cpu=busy(),t=wall();
        for(int j=0;j<reps[k];j++) run(k);
        t=wall()-t;
        cpu=busy()-cpu;
        long misses=faults()-before;
        check();
        printf("%d,%s,%d,%d,%d,%.4f,%.9f,%ld\n",B,names[k].c_str(),r,p,reps[k],cpu,t,misses);
        fflush(stdout);
    }
}
