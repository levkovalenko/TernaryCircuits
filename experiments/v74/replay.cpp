#include "../v46/common.hpp"
#include "tile.hpp"
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;
struct Projection {
    int m,g;
    size_t input,output;
    vector<Seven42> base;
    vector<Tile74> tiles;
    vector<uint16_t> dict;
};
int main(int argc,char **argv){
    assert(argc==4);
    int half=atoi(argv[3]),count=0;
    size_t full=0;
    const bool tile=string(argv[2])=="tile";
    assert(tile || string(argv[2])=="control");
    ifstream f(argv[1],ios::binary);
    vector<Projection> layers;
    string name;
    int m,g;
    long long offset,nnz;
    size_t stride=0,outputs=0,bytes=0;
    while(cin>>name>>m>>g>>offset>>nnz){
        size_t start=full;
        full+=g*4;
        if((count++>=200)!=half) continue;
        size_t n=size_t(m)*g;
        vector<uint8_t> data(28*n);
        f.seekg(offset); f.read((char*)data.data(),data.size());
        assert(f);
        layers.emplace_back();
        auto &P=layers.back();
        P.m=m; P.g=g; P.input=start; P.output=outputs;
         outputs+=m;
        if(!tile){
            P.base.resize(n/16);
            pack39(P.base.data(),data.data(),m,g,SEVEN42);
            bytes+=30*n;
        }else{
            P.tiles.resize(n/16);
            vector<int> idx(65536,-1);
            P.dict.push_back(0);
            for(int r=0;r<m;r++) for(int j=0;j<g;j++){
                auto p=&data[28*(r*g+j)];
                uint8_t u[128];
                unpack(p,u);
                auto s=get(p+26);
                if(idx[s]<0){idx[s]=P.dict.size()-1;P.dict.push_back(s);}
                pack74(P.tiles[(j*m+r)/16],r%16,u,idx[s]);
            }
            assert(P.dict.size()<=4097);
            P.dict[0]=P.dict.size()-1;
            bytes+=27*n+2*P.dict.size();
        }
    }
    assert(count==401 && layers.size()==size_t(200+half));
    stride=full;
    ifstream trace("../v48/cache/q8.bin",ios::binary);
    vector<block_q8_0> q(64*stride);
    trace.read((char*)q.data(),q.size()*sizeof(block_q8_0));
    assert(trace && trace.peek()==EOF);
    vector<float> out(outputs*4);
    auto step=[&](int token,float *dest){
        for(const auto &P:layers){
            auto a=q.data()+token*stride+P.input;
            auto y=dest+P.output;
            fill_n(y,P.m,0.f);
            for(int j=0;j<P.g;j++){
                if(tile) vector74(P.tiles.data()+j*(P.m/16),P.m/16,P.dict.data(),a+j*4,y);
                else seven42<1>(P.base.data()+j*(P.m/16),P.m/16,a+j*4,4*P.g,&y);
            }
        }
        asm volatile("" ::: "memory");
    };
    step(30,out.data()); step(31,out.data());
    puts("mode,round,first,steps,weights,outputs,busy_s,wall_s,majflt");
    for(int round=0;round<6;round++){
        int first=32+round*4;
        auto maj=faults();
        double cpu=busy(),t=wall();
        for(int i=0;i<4;i++) step(first+i,out.data()+i*outputs);
        t=wall()-t; cpu=busy()-cpu;
        printf("%s,%d,%d,4,%zu,%zu,%.4f,%.9f,%ld\n",argv[2],round,first,bytes,outputs,cpu,t,faults()-maj);
        fflush(stdout);
        for(int i=0;i<4;i++){
            ofstream dump("cache/"+string(argv[2])+"-"+to_string(first+i)+".bin",ios::binary);
            assert(dump.write((char*)(out.data()+i*outputs),outputs*sizeof(float)));
        }
    }
}
