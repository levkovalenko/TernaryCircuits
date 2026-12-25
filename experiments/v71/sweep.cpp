#include "../v46/common.hpp"
#include "ggml-cpu-impl.h"
namespace tc17 {
#include "apply.hpp"
}
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream f(argv[1],std::ios::binary);
    std::set<std::pair<int,int>> seen;
    std::string name;
    int rows,ng;
    long long offset,nnz;
    std::mt19937 rng(71);
    puts("matrix,rows,ng,n,round,position,kernel,reps,wall,busy,majflt");
    while(std::cin>>name>>rows>>ng>>offset>>nnz){
        if(name=="output.weight" || !seen.emplace(rows,ng).second) continue;
        int width=128*ng;
        std::vector<uint8_t> data(28LL*ng*rows);
        f.seekg(offset); f.read((char*)data.data(),data.size());
        assert(f);
        std::vector<uint64_t> weights(bytes44(SEVEN42)*ng*rows/8);
        pack39(weights.data(),data.data(),rows,ng,SEVEN42);
        std::vector<float> input(width*128),out(rows*128),ref;
        for(auto &v:input) v=(int(rng()%2049)-1024)/256.f;
        ggml_tensor w{},x{},y{};
        w.data=weights.data();
        w.ne[0]=x.ne[0]=width;
        w.ne[1]=y.ne[0]=rows;
        x.data=input.data(); y.data=out.data();
        x.type=y.type=GGML_TYPE_F32;
        x.ne[2]=x.ne[3]=y.ne[2]=y.ne[3]=1;
        x.nb[0]=y.nb[0]=sizeof(float);
        x.nb[1]=width*sizeof(float); y.nb[1]=rows*sizeof(float);
        y.src[0]=&w; y.src[1]=&x;
        y.op=GGML_OP_MUL_MAT;
        ggml_compute_params params{};
        params.nth=1;
        std::vector<block_q8_0> q(131*ng*4);
        params.wdata=q.data();
        const char *names[]={"b32F","pad2","rev4"};
        for(int n:{3,7,8,15,16,17,31,32,33,63,64,95,104,127,128}){
            x.ne[1]=y.ne[1]=n;
            params.wsize=(n+3)*ng*4*sizeof(block_q8_0);
            assert(!setenv("TC_KERNEL",names[0],1));
            assert(apply39(&params,&y));
            ref=out;
            int reps=std::max(1,int(1100000000LL/(1LL*n*width*rows)));
            for(int r=0;r<3;r++) for(int j=0;j<3;j++){
                auto mode=names[(j+r)%3];
                assert(!setenv("TC_KERNEL",mode,1));
                std::fill_n(out.data(),rows*n,-9999.f);
                long faults0=faults();
                double cpu=busy(),t=wall();
                for(int l=0;l<reps;l++) assert(apply39(&params,&y));
                t=wall()-t; cpu=busy()-cpu;
                assert(!memcmp(ref.data(),out.data(),n*rows*sizeof(float)));
                printf("%s,%d,%d,%d,%d,%d,%s,%d,%.9f,%.4f,%ld\n",name.c_str(),rows,ng,n,r,j,mode,reps,t,cpu,faults()-faults0);
                fflush(stdout);
            }
        }
    }
    assert(seen.size()==7);
}
