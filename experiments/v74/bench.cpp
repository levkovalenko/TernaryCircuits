#include "../v46/common.hpp"
#include "codec.hpp"
#include "tile.hpp"
#include <algorithm>
#include <array>
#include <vector>
#include <numeric>
using namespace std;

static uint64_t digits74[6561];
static inline int dot32(uint64_t a,const int8_t *q){
    const auto lo=digits74[a%6561]; a/=6561;
    const auto b=digits74[a%6561]; a/=6561;
    const auto c=digits74[a%6561]; a/=6561;
    auto w=_mm256_set_epi64x(digits74[a],c,b,lo);
    auto z=_mm256_dpbusd_epi32(_mm256_setzero_si256(),w,
                                _mm256_loadu_si256((const __m256i*)q));
    auto v=_mm_add_epi32(_mm256_extracti128_si256(z,1),_mm256_castsi256_si128(z));
    v=_mm_add_epi32(v,_mm_srli_si128(v,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v,_mm_srli_si128(v,4)));
}
static void product74(const Word74 *p,int m,const uint16_t *dict,const block_q8_0 *q,float *y){
    int bias[4]; float scale[4];
    for(int h=0;h<4;h++){
        bias[h]=-accumulate(q[h].qs,q[h].qs+32,0);
        scale[h]=_cvtsh_ss(q[h].d);
    }
    for(int r=0;r<m;r++){
        unsigned id=0;
        float sum=0;
        #pragma GCC unroll 4
        for(int h=0;h<4;h++){
            uint64_t w=0;
            const int offset=54*h,shift=offset%8;
            memcpy(&w,p[r].bytes+offset/8,(shift+54+7)/8);
            w>>=shift;
            id|=((w>>51)&7)<<(3*h);
            auto z=dot32(w&((1ULL<<51)-1),q[h].qs)+bias[h];
            sum=h?__builtin_fmaf(z,scale[h],sum):z*scale[h];
        }
        y[r]=__builtin_fmaf(sum,_cvtsh_ss(dict[id]),y[r]);
    }
}
int main(int argc,char **argv){
    assert(argc==2);
    for(int i=0;i<6561;i++){
        int v=i;
        for(int k=0;k<8;k++,v/=3) digits74[i]|=uint64_t(v%3)<<(8*k);
    }
    ifstream f(argv[1],ios::binary),inputs("cache/q.bin",ios::binary);
    string name;
    int m,g;
    long long offset,nnz;
    int shapes=0;
    puts("matrix,round,position,kernel,repeats,busy_s,wall_s,majflt");
    while(cin>>name>>m>>g>>offset>>nnz){
        size_t n=size_t(m)*g;
        vector<uint8_t> data(28*n);
        f.seekg(offset); f.read((char*)data.data(),data.size());
        vector<block_q8_0> q(4*g);
        inputs.read((char*)q.data(),q.size()*sizeof(block_q8_0));
        assert(inputs && f);
        vector<Seven42> base(n/16);
        pack39(base.data(),data.data(),m,g,SEVEN42);
        vector<Word74> packed(n);
        vector<Tile74> tiles(n/16);
        vector<int> idx(65536,-1);
        vector<uint16_t> dict;
        for(int r=0;r<m;r++) for(int j=0;j<g;j++){
            auto p=&data[28*(r*g+j)];
            uint8_t u[128];
            unpack(p,u);
            auto s=get(p+26);
            if(idx[s]<0){idx[s]=dict.size();dict.push_back(s);}
            pack74(tiles[(j*m+r)/16],r%16,u,idx[s]);
            packed[j*m+r]=encode74(u,idx[s]);
        }
        vector<uint16_t> header(1,dict.size());
        header.insert(header.end(),dict.begin(),dict.end());
        vector<float> out(m),expected;
        float *y=out.data();
        auto run=[&](int k){
            fill_n(y,m,0.f);
            for(int j=0;j<g;j++){
                if(k==2) vector74(tiles.data()+j*(m/16),m/16,header.data(),q.data()+4*j,y);
                else if(k) product74(packed.data()+j*m,m,dict.data(),q.data()+4*j,y);
                else seven42<1>(base.data()+j*(m/16),m/16,q.data()+4*j,4*g,&y);
            }
            asm volatile("" ::: "memory");
        };
        run(0); expected=out;
        run(1); assert(!memcmp(expected.data(),y,m*sizeof(float)));
        run(2); assert(!memcmp(expected.data(),y,m*sizeof(float)));
        for(int round=0;round<6;round++) for(int pos=0;pos<3;pos++){
            int k=(round+(round<3?pos:2-pos))%3;
            int reps=max(1,int((k==2?5000000LL:k?1000000LL:16000000LL)/n));
            auto maj=faults();
            double cpu=busy(),t=wall();
            for(int r=0;r<reps;r++) run(k);
            t=wall()-t; cpu=busy()-cpu;
            assert(!memcmp(expected.data(),y,m*sizeof(float)));
            printf("%s,%d,%d,%s,%d,%.4f,%.9f,%ld\n",name.c_str(),round,pos,k==2?"tile":k?"v74":"control",reps,cpu,t,faults()-maj);
            fflush(stdout);
        }
        shapes++;
    }
    assert(shapes==8 && inputs.peek()==EOF);
}
