#include "../v46/common.hpp"
#include "lookup.hpp"
using namespace std;

static void test(){
    // Every four-trit code, random and extremal activations.
    mt19937 rng(61);
    for(int r=0;r<1024;r++){
        int8_t q[4];
        for(int j=0;j<4;j++) q[j]=r<16?((r>>j)&1?127:-128):int(rng()%256)-128;
        auto t=build61(q);
        alignas(64) uint8_t lo[128],hi[128];
        _mm512_store_si512(lo,t.l0); _mm512_store_si512(lo+64,t.l1);
        _mm512_store_si512(hi,t.h0); _mm512_store_si512(hi+64,t.h1);
        for(int c=0;c<81;c++){
            int d=0;
            for(int j=0,x=c;j<4;j++,x/=3) d+=q[j]*(x%3-1);
            assert(int16_t(lo[c]+256*hi[c])==d);
        }
    }
}

int main(int argc,char **argv){
    test();
    assert(argc==2);
    ifstream model(argv[1],ios::binary),inputs("cache/inputs",ios::binary);
    string name;
    int rows,ng;
    long long offset,nnz;
    puts("matrix,mode,round,position,repeats,busy_s,wall_s,majflt");
    while(cin>>name>>rows>>ng>>offset>>nnz){
        int n=rows/64;
        assert(rows==64*n);
        vector<uint8_t> data(28LL*ng*rows);
        vector<block_q8_0> q(64*4*ng);
        model.seekg(offset); model.read((char*)data.data(),data.size());
        inputs.read((char*)q.data(),q.size()*sizeof(block_q8_0));
        assert(inputs && model);
        vector<Seven42> v42(n*ng*4);
        vector<Block61<true>> dense(n*ng);
        vector<Block61<false>> full(n*ng);
        for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
            uint8_t u[128];
            auto p=&data[28LL*(r*ng+g)];
            unpack(p,u);
            auto d=get(p+26);
            auto &t=v42[g*n*4+r/16];
            t.scale[r%16]=d;
            encode42(t,r%16,u);
            encode61(dense[g*n+r/64],r%64,u,d);
            encode61(full[g*n+r/64],r%64,u,d);
        }
        vector<float> out(rows),expected;
        auto run=[&](int k,int step){
            auto a=q.data()+step*4*ng;
            float *y=out.data();
            fill(out.begin(),out.end(),0.f);
            for(int g=0;g<ng;g++){
                if(!k) seven42<1>(v42.data()+g*n*4,4*n,a+4*g,4*ng,&y);
                else if(k==1) group61(dense.data()+g*n,n,a+4*g,y);
                else group61(full.data()+g*n,n,a+4*g,y);
            }
            asm volatile("" ::: "memory");
        };
        for(int i=0;i<64;i++){
            run(0,i); expected=out;
            for(int k=1;k<=2;k++){
                run(k,i);
                assert(!memcmp(expected.data(),out.data(),rows*sizeof(float)));
            }
        }
        int reps[3];
        for(int k=0;k<3;k++){
            double t=wall();
            for(int i=0;i<4;i++) run(k,i);
            double dt=wall()-t;
            reps[k]=max(1,int(ceil(0.18/(16*dt))));
        }
        for(int r=0;r<6;r++) for(int pos=0;pos<3;pos++){
            int k=(r+(r<3?pos:2-pos))%3;
            auto before=faults();
            auto cpu=busy(),t=wall();
            for(int rep=0;rep<reps[k];rep++) for(int i=0;i<64;i++) run(k,i);
            t=wall()-t; cpu=busy()-cpu;
            printf("%s,%s,%d,%d,%d,%.4f,%.9f,%ld\n",name.c_str(),k==0?"v42":k==1?"lut7":"lut8",
                r,pos,reps[k],cpu,t,faults()-before);
            fflush(stdout);
        }
    }
    assert(inputs.peek()==EOF);
}
