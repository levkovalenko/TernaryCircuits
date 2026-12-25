#include "../v46/common.hpp"
#include "ggml-cpu-impl.h"
namespace tc17 {
#include "apply.hpp"
namespace wide256 {
#include "wide256.hpp"
}
}
static constexpr int limit=256, guard=32;
static constexpr float marker=-777777.f;

int main(int argc, char **argv){
    assert(argc==2);
    std::ifstream file(argv[1], std::ios::binary);
    std::set<std::pair<int,int>> shapes;
#ifdef TEST_STRIPE
    std::mt19937 rng(316);
    constexpr int split_modes=1;
    const char *names[]={"rev4","wide32","wide16"};
    const int lengths[]={256};
#else
    std::mt19937 rng(256);
    constexpr int split_modes=2;
    const char *names[]={"adaptive","rev4","wide"};
    const int lengths[]={129,232,256};
#endif
    std::string name;
    int rows,ng;
    long long offset,nnz;
    puts("matrix,rows,ng,n,round,position,kernel,wall,busy,majflt,values");
    while(std::cin>>name>>rows>>ng>>offset>>nnz){
        if(name=="output.weight" || !shapes.emplace(rows,ng).second) continue;
        auto width=128*ng;
        std::vector<uint8_t> data(28LL*ng*rows);
        file.seekg(offset); file.read((char*)data.data(),data.size());
        assert(file);
        std::vector<uint64_t> weights(bytes44(SEVEN42)*ng*rows/8);
        pack39(weights.data(),data.data(),rows,ng,SEVEN42);
        std::vector<float> input(width*limit), result(rows*limit+2*guard), ref;
        std::vector<block_q8_0> q(limit*ng*4);
        for(auto &v:input) v=(int(rng()%2049)-1024)/256.f;
        ggml_tensor w{},x{},y{};
        w.data=weights.data();
        w.ne[0]=x.ne[0]=width;
        w.ne[1]=y.ne[0]=rows;
        x.type=y.type=GGML_TYPE_F32;
        x.ne[2]=x.ne[3]=y.ne[2]=y.ne[3]=1;
        x.nb[0]=y.nb[0]=sizeof(float);
        x.nb[1]=width*sizeof(float); y.nb[1]=rows*sizeof(float);
        y.src[0]=&w; y.src[1]=&x;
        y.op=GGML_OP_MUL_MAT;
        ggml_compute_params params{};
        params.nth=1;
        params.wdata=q.data();
        params.wsize=q.size()*sizeof(block_q8_0);
        auto start=result.data()+guard;
        auto project=[&](int n, int mode){
            if(mode<split_modes){
                for(int b=0;b<n;b+=128){
                    x.ne[1]=y.ne[1]=std::min(n-b,128);
                    x.data=input.data()+b*width;
                    y.data=start+b*rows;
                    assert(apply39(&params,&y));
                }
                return;
            }
            int lanes=(n+3)&~3;
            assert(n>128 && lanes<=limit);
            float *out[limit];
            auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
            for(int j=0;j<n;j++){
                out[j]=start+j*rows;
                quant(input.data()+j*width,q.data()+j*ng*4,width);
            }
            static std::vector<float> dummy;
            if(lanes!=n){
                dummy.resize((lanes-n)*rows);
                for(int j=n;j<lanes;j++) out[j]=dummy.data()+(j-n)*rows;
                memset(q.data()+n*ng*4,0,(lanes-n)*ng*4*sizeof(block_q8_0));
            }
#ifdef TEST_STRIPE
            if(mode==2){
                wide256::tensor67<4,true,1,16>(reinterpret_cast<const Seven42 *>(weights.data()),rows,ng,q.data(),out,lanes);
                return;
            }
#endif
            wide256::tensor67<4,true,1,32>(reinterpret_cast<const Seven42 *>(weights.data()),rows,ng,q.data(),out,lanes);
        };
        for(int n:lengths){
            const int count=n*rows;
            for(int r=-1;r<6;r++) for(int j=0;j<3;j++){
                // All six permutations. One untimed warmup per candidate.
                int mode=r<0?j:(r/2+(r%2?2-j:j))%3;
                assert(!setenv("TC_KERNEL",names[mode],1));
                std::fill(result.begin(),result.end(),marker);
                auto faults0=faults();
                double cpu=busy(),t=wall();
                project(n,mode);
                t=wall()-t; cpu=busy()-cpu;
                auto major=faults()-faults0;
                if(r<0 && j==0){
                    ref.assign(start,start+count);
                    for(float v:ref) assert(std::isfinite(v) && v!=marker);
                }
                assert(!memcmp(start,ref.data(),count*sizeof(float)));
                for(int k=0;k<guard;k++) assert(result[k]==marker && start[count+k]==marker);
                if(r<0) continue;
                printf("%s,%d,%d,%d,%d,%d,%s,%.9f,%.2f,%ld,%d\n",
                       name.c_str(),rows,ng,n,r,j,names[mode],t,cpu,major,count);
                fflush(stdout);
            }
        }
    }
    assert(shapes.size()==7);
}
