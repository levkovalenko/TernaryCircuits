// Exercise the installed dispatcher including workspace padding and partial stripes.
#include "../v46/common.hpp"
#include "ggml-cpu-impl.h"
namespace tc17 {
#include "apply.hpp"
}
int main(){
    constexpr int rows=544, ng=3, width=128*ng;
    std::mt19937 rng(81);
    std::vector<Seven42> weights(rows/16*ng);
    for(auto &tile:weights) for(int j=0;j<16;j++){
        uint8_t u[128];
        for(auto &t:u) t=rng()%3;
        encode42(tile,j,u);
        tile.scale[j]=_cvtss_sh((1+rng()%80)*0.0001f,0);
    }
    std::vector<float> input(width*128);
    for(auto &v:input) v=(int(rng()%2049)-1024)/256.f;
    ggml_tensor w{},x{},y{};
    w.data=weights.data();
    w.ne[0]=x.ne[0]=width;
    w.ne[1]=y.ne[0]=rows;
    x.data=input.data();
    x.type=y.type=GGML_TYPE_F32;
    x.ne[2]=x.ne[3]=y.ne[2]=y.ne[3]=1;
    x.nb[0]=y.nb[0]=sizeof(float);
    x.nb[1]=width*sizeof(float);
    y.nb[1]=rows*sizeof(float);
    y.src[0]=&w;
    y.src[1]=&x;
    y.op=GGML_OP_MUL_MAT;
    ggml_compute_params params{};
    params.nth=1;
    for(int type=0;type<3;type++){
    if(type==1){
        // Repeated rows, including nonadjacent repetitions and partial tiles.
        for(int i=1;i<128;i++) if(i%3) std::copy_n(input.data()+width*(i/4),width,input.data()+width*i);
    }
    if(type==2) std::fill(input.begin(),input.end(),0.f);
    for(int n=1;n<=128;n++){
        x.ne[1]=y.ne[1]=n;
        params.wsize=(n+3)*ng*4*sizeof(block_q8_0);
        std::vector<float> reference;
        for(auto name:{"b32F","quartet","unique"}){
            if(setenv("TC_KERNEL",name,1)) return 1;
            std::vector<uint8_t> work(params.wsize+64,0xab);
            params.wdata=work.data();
            std::vector<float> out(rows*(n+3),-9999.f);
            y.data=out.data();
            if(!apply39(&params,&y)) return 2;
            if(!std::all_of(work.begin()+params.wsize,work.end(),[](auto b){return b==0xab;})) return 3;
            if(!std::all_of(out.begin()+rows*n,out.end(),[](float f){return f==-9999.f;})) return 4;
            if(reference.empty()) reference=out;
            else if(memcmp(reference.data(),out.data(),rows*n*sizeof(float))) return 5;
        }
    }
    }
    puts("1..128 tokens: random, interleaved duplicates and zero rows, seed 81, V81/V82 bitwise vs b32F, guards intact");
}
