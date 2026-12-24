#include "../v46/common.hpp"
namespace tc17 {
#include "single.hpp"
}
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::set<std::pair<int,int>> seen;
    std::string name;
    int m,ng;
    long long offset,nnz;
    std::mt19937 rng(47);
    puts("matrix,rows,groups,kernel,round,position,repeats,busy_s,wall_s,majflt");
    while(std::cin>>name>>m>>ng>>offset>>nnz){
        if(!seen.emplace(m,ng).second) continue;
        size_t blocks=size_t(m)*ng;
        std::vector<uint8_t> data(blocks*28);
        f.seekg(offset); f.read((char *)data.data(),data.size());
        assert(f);
        int nt=m/16;
        std::vector<Seven42> t(blocks/16);
        pack39(t.data(),data.data(),m,ng,SEVEN42);
        std::vector<block_q8_0> q(4*ng);
        for(auto &x:q){
            x.d=_cvtss_sh((1+rng()%80)*0.0001f,0);
            for(auto &v:x.qs) v=int(rng()%256)-128;
        }
        std::vector<float> out(m),ref;
        float *y=out.data();
        using Fn=decltype(&single47<0,false,false>);
        Fn funcs[]={nullptr,single47<0,false,false>,single47<0,true,false>,single47<0,false,true>,
            single47<0,true,true>,single47<4,true,true>,single47<8,true,true>,single47<12,false,true>};
        const char *tags[]={"v42","transpose","fused","stream","streamF","F4","F8","S12"};
        auto run=[&](int i){
            std::fill(out.begin(),out.end(),0.f);
            for(int g=0;g<ng;g++){
                auto w=t.data()+g*nt;
                if(!i) seven42<1>(w,nt,q.data()+g*4,4*ng,&y);
                else funcs[i](w,nt,q.data()+g*4,y);
            }
            asm volatile("" ::: "memory");
        };
        run(0); ref=out;
        int rep=std::max(1,int(4200000000LL/(blocks*128)));
        for(int r=0;r<5;r++) for(int p=0;p<8;p++){
            int i=(p*5+3*r)%8;
            long major=faults();
            double a=busy(),start=wall();
            for(int j=0;j<rep;j++) run(i);
            double elapsed=wall()-start,cpu=busy()-a;
            assert(!memcmp(out.data(),ref.data(),out.size()*sizeof(float)));
            printf("%s,%d,%d,%s,%d,%d,%d,%.4f,%.9f,%ld\n",name.c_str(),m,ng,tags[i],r,p,rep,cpu,elapsed,faults()-major);
            fflush(stdout);
        }
    }
    assert(seen.size()==8);
}
