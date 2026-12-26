// Only in the probe build. The four modes share each immutable representation.
#include <fstream>
#include <random>
namespace bench16 {
struct Projection {
    int m,ng;
    bool tail;
    ggml_tensor w[2]{},x{},op{};
    std::vector<float> input,result;
    std::vector<uint8_t> scratch;
    tc17::ram12::Region bytes[2];
    ggml_compute_params p{};
    void init(ggml_backend_buffer *buffer,FILE *src,const char *name,int rows,int groups,long off){
        using namespace tc17;
        m=rows;
        ng=groups;
        tail=tail12(name);
        size_t count=size_t(m)*ng;
        std::vector<uint8_t> raw(count*28);
        GGML_ASSERT(!fseek(src,off,SEEK_SET));
        GGML_ASSERT(fread(raw.data(),1,raw.size(),src)==raw.size());
        for(int k=0;k<2;k++){
            ggml_tensor &weight=w[k];
            weight.buffer=buffer;
            strncpy(weight.name,name,sizeof(weight.name)-1);
            weight.type=GGML_TYPE_PTQ1_0;
            weight.ne[0]=ng*128; weight.ne[1]=m; weight.ne[2]=weight.ne[3]=1;
            weight.nb[0]=28; weight.nb[1]=ng*28; weight.nb[2]=weight.nb[3]=count*28;
            probe16=k ? Mode12::Hybrid : Mode12::Dict;
            bytes[k].alloc(storage_width(&weight)*count);
            weight.data=bytes[k].ptr;
            store_weights(&weight,raw.data(),m,ng);
            GGML_ASSERT(layout12(&weight)==(k ? (tail ? 42:57) : 80));
        }
        // Controlled finite inputs, independent of all text and continuations.
        int maxn=tail?1:16;
        std::mt19937 rng(1731+ng);
        input.resize(maxn*ng*128);
        for(auto &v:input) v=(int(rng()%2049)-1024)/512.f;
        result.resize(maxn*m);
        scratch.resize(128*ng*4*sizeof(block_q8_0));
        p.nth=1; p.wdata=scratch.data(); p.wsize=scratch.size();
        op.src[1]=&x;
        op.op=GGML_OP_MUL_MAT;
        for(auto *t:{&x,&op}){
            t->type=GGML_TYPE_F32;
            t->ne[0]=t==&x ? ng*128:m;
            t->ne[2]=t->ne[3]=1;
            t->nb[0]=4; t->nb[1]=4*t->ne[0];
        }
        x.data=input.data(); op.data=result.data();
    }
    void run(int n,int which){
        op.src[0]=&w[which];
        for(auto *t:{&x,&op}){
            t->ne[1]=tail?1:n;
            t->nb[2]=t->nb[3]=t->ne[1]*t->nb[1];
        }
        GGML_ASSERT(tc17::execute_weights(&p,&op));
    }
};
static uint64_t stamp(clockid_t clock){
    timespec t;
    GGML_ASSERT(!clock_gettime(clock,&t));
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
} // namespace bench16

extern "C" __attribute__((visibility("default"))) void tc_probe16(const char *);
extern "C" void tc_probe16(const char *model){
    using namespace bench16;
    ggml_backend_buffer buffer{};
    Projection proj[8];
    const char *names[]={"blk.0.ffn_gate.weight","blk.63.ffn_gate.weight",
        "blk.0.ffn_up.weight","blk.63.ffn_up.weight","blk.47.ffn_gate.weight",
        "blk.63.ffn_down.weight","blk.47.ffn_up.weight","output.weight"};
    FILE *src=fopen(model,"rb");
    GGML_ASSERT(src);
    std::ifstream manifest("cache/manifest");
    int rows,ng,n=0;
    long off,nz;
    std::string name;
    while(manifest>>name>>rows>>ng>>off>>nz){
        for(int j=0;j<8;j++) if(name==names[j]){
            proj[j].init(&buffer,src,names[j],rows,ng,off); n++;
        }
    }
    GGML_ASSERT(n==8);
    fclose(src);
    std::vector<std::string> arms;
    std::ifstream order("schedule.txt");
    while(order>>name) arms.push_back(name);
    GGML_ASSERT(arms.size()==16);
    for(int width:{1,16}){
        for(auto &a:proj){
            a.run(width,0);
            auto first=a.result;
            a.run(width,1);
            auto count=a.m*a.op.ne[1];
            GGML_ASSERT(!memcmp(first.data(),a.result.data(),count*4));
            for(int j=0;j<count;j++) GGML_ASSERT(std::isfinite(a.result[j]));
            printf("CHECK,%d,%s,%lld\n",width,a.w[0].name,(long long)count);
        }
        // Two adjacent passes per matrix versus two full sweeps, same work.
        for(int r=0;r<8;r++) for(int s=0;s<4;s++){
            auto &arm=arms[(r%4)*4+s];
            bool a=arm.find('A')!=std::string::npos;
            bool b=arm.find('B')!=std::string::npos;
            for(int first=0;first<2;first++){
                bool stream=bool(first^(r/4));
                auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID),wall=stamp(CLOCK_MONOTONIC);
                for(int k=0;k<16;k++){
                    auto &v=proj[stream?k%8:k/2];
                    v.run(width,v.tail?b:a);
                }
                wall=stamp(CLOCK_MONOTONIC)-wall;
                cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-cpu;
                printf("TIME,%d,%d,%d,%s,%s,%llu,%llu\n",width,r,s,arm.c_str(),
                       stream?"alternating":"adjacent",(unsigned long long)cpu,(unsigned long long)wall);
            }
        }
        for(int j=0;j<8;j++) for(int r=0;r<8;r++) for(int s=0;s<2;s++){
            auto &v=proj[j];
            int fmt=(r+s)%2;
            auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID),wall=stamp(CLOCK_MONOTONIC);
            v.run(width,fmt);
            wall=stamp(CLOCK_MONOTONIC)-wall;
            cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-cpu;
            printf("ONE,%d,%d,%s,%d,%llu,%llu\n",width,r,v.w[0].name,fmt,
                (unsigned long long)cpu,(unsigned long long)wall);
        }
    }
    buffer.iface.free_buffer(&buffer);
}
