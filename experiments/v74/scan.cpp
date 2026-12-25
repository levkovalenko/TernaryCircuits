#include "codec.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <map>
#include <algorithm>
#include <cstdio>
#include <omp.h>
using namespace std;
using Bytes=vector<uint8_t>;
using Counts=array<uint64_t,9>;
struct Stats {Counts left{},above{},layer{};};
static void unpack(const uint8_t *src, uint8_t *u){
    for(int j=0,p=1;j<5;j++,p*=3){
        for(int i=0;i<16;i++) u[j*16+i]=(uint8_t(src[i]*p)*3)>>8;
        for(int i=0;i<8;i++) u[80+j*8+i]=(uint8_t(src[16+i]*p)*3)>>8;
        if(j<4) for(int i=0;i<2;i++) u[120+j*2+i]=(uint8_t(src[24+i]*p)*3)>>8;
    }
}
int main(int argc,char **argv){
    assert(argc==2);
    ifstream f(argv[1],ios::binary);
    map<string,Bytes> prev;
    string name;
    int rows,ng,nm=0;
    uint64_t offset,nnz;
    puts("name,groups,scales,bytes,train_left,test_left,train_above,test_above,train_layer,test_layer");
    while(cin>>name>>rows>>ng>>offset>>nnz){
        size_t n=size_t(rows)*ng;
        auto family=name.substr(name.find('.',4)+1);
        auto &old=prev[family];
        assert(old.empty() || old.size()==128*n);
        Bytes data(28*n),u(128*n);
        f.seekg(offset); f.read((char*)data.data(),data.size()); assert(f);
        array<int,65536> idx;
        idx.fill(-1);
        vector<uint16_t> dict;
        for(size_t i=0;i<n;i++){
            uint16_t s;
            memcpy(&s,&data[28*i+26],2);
            if(idx[s]<0){idx[s]=dict.size();dict.push_back(s);}
        }
        assert(dict.size()<=4096);
        vector<Word74> packed(n);
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++){
            auto row=&u[128*i];
            auto p=&data[28*i];
            unpack(p,row);
            packed[i]=encode74(row,idx[p[26]+256*p[27]]);
        }
        // Fixed group stream, 2-byte dictionary count and raw FP16 words.
        vector<array<Stats,2>> parts(omp_get_max_threads());
        uint64_t active=0;
        #pragma omp parallel for schedule(static) reduction(+:active)
        for(size_t i=0;i<n;i++){
            uint8_t back[128];
            auto id=decode74(packed[i],back);
            assert(id<dict.size() && !memcmp(&dict[id],&data[28*i+26],2));
            assert(!memcmp(back,&u[128*i],128));
            auto &s=parts[omp_get_thread_num()][i>=n/2];
            const auto *v=&u[128*i];
            const auto *top=i>=size_t(ng)?v-128*ng:nullptr;
            const auto *last=old.empty()?nullptr:&old[128*i];
            for(int j=0;j<128;j++){
                unsigned t=v[j];
                active+=(t!=1);
                // Exclude the first column and first row of each half from
                // all contexts so the marginal prediction target is identical.
                if(j && i%(n/2)>=size_t(ng)){
                    ++s.left[3*v[j-1]+t];
                    ++s.above[3*top[j]+t];
                    if(last) ++s.layer[3*last[j]+t];
                }
            }
        }
        assert(active==nnz);
        cout<<name<<','<<n<<','<<dict.size()<<','<<27*n+2+2*dict.size();
        for(auto member:{&Stats::left,&Stats::above,&Stats::layer})
            for(int h=0;h<2;h++){
                Counts sum{};
                for(auto &part:parts)
                    for(int i=0;i<9;i++) sum[i]+=(part[h].*member)[i];
                cout<<',';
                for(int i=0;i<9;i++) cout<<(i?" ":"")<<sum[i];
            }
        cout<<endl;
        if(name!="output.weight") old.swap(u);
        nm++;
    }
    assert(nm==401);
}
