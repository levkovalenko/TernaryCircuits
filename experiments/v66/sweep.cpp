#include "common.hpp"
struct Variant {
    const char *name;
    decltype(&ref66) fn;
};
static const Variant methods[]={
    {"v46",ref66},
    {"f2s8",tensor66<2,false,true,8>},
    {"f4s8",tensor66<4,false,true,8>},
    {"f8s8",tensor66<8,false,true,8>},
    {"n4s8",tensor66<4,false,false,8>},
    {"n8s8",tensor66<8,false,false,8>},
    {"f4s1",tensor66<4,false,true,1>},
    {"f4s32",tensor66<4,false,true,32>},
    {"r4s8",tensor66<4,true,true,8>}
};
int main(int argc,char **argv){
    assert(argc==2);
    ifstream f(argv[1],ios::binary),inputs("cache/inputs",ios::binary);
    string name;
    int rows,ng;
    long long offset,nnz;
    constexpr int m=sizeof(methods)/sizeof(Variant);
    puts("matrix,tokens,round,position,mode,repeats,busy_s,wall_s,majflt");
    while(cin>>name>>rows>>ng>>offset>>nnz){
        vector<uint8_t> data(28LL*ng*rows);
        vector<block_q8_0> q(128*4*ng);
        f.seekg(offset); f.read((char*)data.data(),data.size());
        inputs.read((char*)q.data(),q.size()*sizeof(block_q8_0)/2);
        assert(inputs && f);
        copy_n(q.data(),q.size()/2,q.data()+q.size()/2);
        vector<Seven42> tiles(ng*rows/16);
        for(int r=0;r<rows;r++) for(int g=0;g<ng;g++){
            uint8_t u[128];
            auto p=&data[28LL*(r*ng+g)];
            unpack(p,u);
            auto &t=tiles[g*(rows/16)+r/16];
            t.scale[r%16]=get(p+26);
            encode42(t,r%16,u);
        }
        vector<float> out(rows*128),expected;
        float *y[128];
        for(int b=0;b<128;b++) y[b]=out.data()+b*rows;
        for(int n:{104,128}){
            auto run=[&](int k){
                methods[k].fn(tiles.data(),rows,ng,q.data(),y,n);
                asm volatile("" ::: "memory");
            };
            run(0); expected=out;
            for(int j=1;j<m;j++){
                fill(out.begin(),out.end(),-1.f);
                run(j);
                assert(!memcmp(expected.data(),out.data(),n*rows*sizeof(float)));
            }
            int rep=max(1,int(3500000000LL/(128LL*ng*rows*n)));
            for(int r=0;r<3;r++) for(int j=0;j<m;j++){
                int k=(5*j+3*r)%m;
                auto major=faults();
                double cpu=busy(),t=wall();
                for(int l=0;l<rep;l++) run(k);
                t=wall()-t; cpu=busy()-cpu;
                assert(!memcmp(expected.data(),out.data(),n*rows*sizeof(float)));
                printf("%s,%d,%d,%d,%s,%d,%.4f,%.9f,%ld\n",name.c_str(),n,r,j,methods[k].name,rep,cpu,t,faults()-major);
                fflush(stdout);
            }
        }
    }
    assert(inputs.peek()==EOF);
}
