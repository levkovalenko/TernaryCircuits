#include "common.hpp"
namespace tc17 {
#include "wide.hpp"
}
template<int N> static void product(const Seven42 *t,int nt,int ng,const block_q8_0 *q,float **y){
    for(int g=0;g<ng;g++) seven42<N>(t+g*nt,nt,q+4*g,4*ng,y);
}
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::set<std::pair<int,int>> seen;
    std::string name;
    int m,ng;
    long long offset,nnz;
    std::mt19937 rng(46);
    puts("matrix,rows,groups,block,share,round,position,repeats,busy_s,wall_s,majflt");
    while(std::cin>>name>>m>>ng>>offset>>nnz){
        if(!seen.emplace(m,ng).second || name=="output.weight") continue;
        size_t blocks=size_t(m)*ng;
        std::vector<uint8_t> data(blocks*28);
        f.seekg(offset); f.read((char *)data.data(),data.size());
        assert(f);
        int nt=m/16;
        std::vector<Seven42> t(blocks/16);
        pack39(t.data(),data.data(),m,ng,SEVEN42);
        std::vector<block_q8_0> q(128*4*ng);
        for(auto &x:q){
            x.d=_cvtss_sh((1+rng()%80)*0.0001f,0);
            for(auto &v:x.qs) v=int(rng()%256)-128;
        }
        std::vector<float> out(128*m),ref;
        float *y[128];
        for(int i=0;i<128;i++) y[i]=out.data()+i*m;
        using Fn=decltype(&product<16>);
        Fn funcs[]={product<16>,product<24>,product<32>,product<48>,product<64>,product<128>,product<8>};
        constexpr int sizes[]={16,24,32,48,64,128,8,16,32,64,32,64,32};
        constexpr int share[]={1,1,1,1,1,1,1,4,4,4,8,8,2};
        auto run=[&](int i){
            std::fill(out.begin(),out.end(),0.f);
            for(int j=0;j<128;j+=sizes[i]){
                auto a=q.data()+j*ng*4;
                int n=std::min(sizes[i],128-j);
                if(share[i]==1){
                    int k=n==sizes[i]?i:(n==8?6:2);
                    assert(n==sizes[k]);
                    funcs[k](t.data(),nt,ng,a,y+j);
                }else for(int g=0;g<ng;g++){
                    auto w=t.data()+g*nt;
                    if(share[i]==4) wide46<4>(w,nt,a+4*g,4*ng,y+j,n);
                    if(share[i]==8) wide46<8>(w,nt,a+4*g,4*ng,y+j,n);
                    if(share[i]==2) wide46<2>(w,nt,a+4*g,4*ng,y+j,n);
                }
            }
            asm volatile("" ::: "memory");
        };
        run(0); ref=out;
        int rep=std::max(1,int(4500000000LL/(blocks*128*128)));
        for(int r=0;r<3;r++) for(int p=0;p<13;p++){
            int i=(p*5+4*r)%13;
            long major=faults();
            double a=busy(),start=wall();
            for(int j=0;j<rep;j++) run(i);
            double elapsed=wall()-start,cpu=busy()-a;
            assert(!memcmp(out.data(),ref.data(),out.size()*sizeof(float)));
            printf("%s,%d,%d,%d,%d,%d,%d,%d,%.4f,%.9f,%ld\n",name.c_str(),m,ng,sizes[i],share[i],r,p,rep,cpu,elapsed,faults()-major);
            fflush(stdout);
        }
    }
    assert(seen.size()==8);
}
