#include "../v46/common.hpp"
namespace tc17 {
#include "../v46/wide.hpp"
#include "fused.hpp"
#include "single.hpp"
}
// Odd and short tile counts exercise prefetch boundaries. 3 groups test
// accumulation into a nonzero destination and strided Q8 inputs.
template<int N> static void trial(int nt,std::mt19937 &rng){
    constexpr int ng=3;
    int m=16*nt;
    std::vector<Seven42> t(nt*ng);
    std::vector<Tile> raw(nt*ng);
    for(size_t i=0;i<t.size();i++) for(int row=0;row<16;row++){
        uint8_t u[128];
        for(auto &x:u) x=row<3?row:rng()%3;
        encode42(t[i],row,u);
        raw[i].scale[row]=t[i].scale[row]=_cvtss_sh((1+rng()%80)*0.0001f,0);
        for(int k=0;k<32;k++)
            raw[i].code[64*(k/4)+4*row+k%4]=u[k]+4*u[k+32]+16*u[k+64]+64*u[k+96];
    }
    block_q8_0 q[N*ng*4];
    for(int i=0;i<N*ng*4;i++){
        q[i].d=_cvtss_sh((1+rng()%80)*0.001f,0);
        for(auto &v:q[i].qs) v=i%5==0?-128:i%5==1?127:i%5==2?0:int(rng()%256)-128;
    }
    std::vector<float> out(N*m,0.125f),ref;
    float *y[N];
    for(int b=0;b<N;b++){
        y[b]=out.data()+b*m;
        for(int g=0;g<ng;g++) planes(raw.data()+nt*g,q+4*(b*ng+g),y[b],0,nt);
    }
    ref=out;
    for(int k=0;k<(N==1?5:3);k++){
        std::fill(out.begin(),out.end(),0.125f);
        for(int g=0;g<ng;g++){
            auto w=t.data()+g*nt;
            auto a=q+4*g;
            if(k==0) seven42<N>(w,nt,a,4*ng,y);
            else if constexpr(N==1){
                if(k==1) single47<0,true,true>(w,nt,a,*y);
                if(k==2) single47<12,false,true>(w,nt,a,*y);
                if(k==3) single47<0,true,false>(w,nt,a,*y);
                if(k==4) single47<8,true,true>(w,nt,a,*y);
            }else{
                if(k==1) wide46<2>(w,nt,a,4*ng,y,N);
                if(k==2) fused46<2>(w,nt,a,4*ng,y,N);
            }
        }
        assert(!memcmp(ref.data(),out.data(),out.size()*sizeof(float)));
    }
}
int main(){
    std::mt19937 rng(47);
    for(int nt:{1,4,8,11,12,13,31,64}){
        trial<1>(nt,rng); trial<16>(nt,rng); trial<32>(nt,rng);
    }
    puts("V17 exact: 8 tile counts, 3 scale groups, 1/16/32 tokens, int8 boundaries");
}
