// Exercise the installed dispatcher including workspace padding and partial stripes.
#include "../v46/common.hpp"
#include "ggml-cpu-impl.h"
namespace tc17 {
#include "apply.hpp"
}
int main(){
    constexpr int rows=1024, ng=40, width=128*ng;
    std::mt19937 rng(80);
    constexpr size_t nblocks=rows*ng;
    std::vector<uint8_t> data(28*nblocks),compact(28*nblocks+64,0xab);
    for(size_t i=0;i<nblocks;i++){
        for(int j=0;j<26;j++) data[28*i+j]=rng()%256;
        uint16_t scale=0x2000+i%4096;
        memcpy(&data[28*i+26],&scale,2);
    }
    std::vector<Seven42> weights(nblocks/16);
    pack39(weights.data(),data.data(),rows,ng,SEVEN42);
    auto used=pack80(compact.data(),data.data(),rows,ng);
    if(used!=27*nblocks+8194) return 1;
    if(!std::all_of(compact.begin()+used,compact.end(),[](auto b){return b==0xab;})) return 6;
    std::vector<float> input(width*128);
    for(auto &v:input) v=(int(rng()%2049)-1024)/256.f;
    ggml_tensor w{},x{},y{};
    w.data=compact.data();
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
    for(int n=1;n<=128;n++){
        x.ne[1]=y.ne[1]=n;
        params.wsize=(n+3)*ng*4*sizeof(block_q8_0);
        std::vector<float> reference(rows*n,0.f);
        {
            std::vector<uint8_t> work(params.wsize+64,0xab);
            params.wdata=work.data();
            std::vector<float> out(rows*(n+3),-9999.f);
            y.data=out.data();
            if(!apply39(&params,&y)) return 2;
            if(!std::all_of(work.begin()+params.wsize,work.end(),[](auto b){return b==0xab;})) return 3;
            if(!std::all_of(out.begin()+rows*n,out.end(),[](float f){return f==-9999.f;})) return 4;
            auto q=static_cast<block_q8_0 *>(params.wdata);
            for(int j=0;j<n;j++){
                float *dest=reference.data()+j*rows;
                for(int g=0;g<ng;g++)
                    seven42<1>(weights.data()+g*(rows/16),rows/16,q+4*(j*ng+g),4*ng,&dest);
            }
            if(memcmp(reference.data(),out.data(),rows*n*sizeof(float))) return 5;
        }
    }
    puts("1..128 tokens, 1024 x 5120, seed 80, 4096 scales: V42 bitwise, guards intact");
}
