#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

static double now(clockid_t id) {
    timespec t{};
    if (clock_gettime(id,&t)) throw std::runtime_error("clock_gettime");
    return t.tv_sec+1e-9*t.tv_nsec;
}
struct Sample {
    double busy,idle,irq,steal,queue,proc,cpu,wall;
    rusage ru;
    int core;
    void counters() {
        core=sched_getcpu();
        std::ifstream stat("/proc/stat");
        std::string name,rest;
        while(stat>>name && name!="cpu"+std::to_string(core)) std::getline(stat,rest);
        unsigned long long ticks[8];
        for(auto & tick:ticks) stat>>tick;
        if(!stat) throw std::runtime_error("missing /proc/stat");
        double hz=sysconf(_SC_CLK_TCK);
        busy=(ticks[0]+ticks[1]+ticks[2])/hz;
        idle=(ticks[3]+ticks[4])/hz;
        irq=(ticks[5]+ticks[6])/hz;
        steal=ticks[7]/hz;
        unsigned long long runtime,wait;
        if(!(std::ifstream("/proc/thread-self/schedstat")>>runtime>>wait))
            throw std::runtime_error("schedstat");
        queue=wait*1e-9;
        if(getrusage(RUSAGE_THREAD,&ru)) throw std::runtime_error("getrusage");
    }
    void start() {
        counters();
        proc=now(CLOCK_PROCESS_CPUTIME_ID);
        cpu=now(CLOCK_THREAD_CPUTIME_ID);
        wall=now(CLOCK_MONOTONIC);
    }
    void stop() {
        wall=now(CLOCK_MONOTONIC);
        cpu=now(CLOCK_THREAD_CPUTIME_ID);
        proc=now(CLOCK_PROCESS_CPUTIME_ID);
        counters();
    }
};
// A separate, constant sequential read workload. It is never timed as inference.
static volatile unsigned checksum;
static void probe(const std::vector<unsigned> & mem,int run) {
    auto t=now(CLOCK_THREAD_CPUTIME_ID);
    for(int pass=0;pass<2;++pass) {
        auto s=_mm512_setzero_si512();
        for(size_t i=0;i<mem.size();i+=16)
            s=_mm512_add_epi32(s,_mm512_loadu_si512(mem.data()+i));
        checksum=_mm512_reduce_add_epi32(s);
        asm volatile("" ::: "memory");
    }
    auto dt=now(CLOCK_THREAD_CPUTIME_ID)-t;
    fprintf(stderr,"READ,%d,%zu,%.9f,%u\n",run,mem.size()*sizeof(unsigned)*2,dt,checksum);
}
int main(int argc,char ** argv) {
    if(argc!=4) throw std::runtime_error("model.gguf dump_prefix repeats");
    const char * mode=std::getenv("TC17");
    std::string prefix=argv[2];
    int repeats=std::stoi(argv[3]);
    if(!mode || repeats<1) return 1;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto t=now(CLOCK_MONOTONIC);
    auto * model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 2;
    fprintf(stderr,"LOAD,%.6f\n",now(CLOCK_MONOTONIC)-t);
    auto * vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=128;
    cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=1;
    cp.offload_kqv=false;
    cp.no_perf=true;
    auto * ctx=llama_init_from_model(model,cp);
    if(!ctx || nv!=248320) return 3;
    std::string text="The capital of France is";
    std::vector<llama_token> prompt(128);
    int n=llama_tokenize(vocab,text.data(),text.size(),prompt.data(),prompt.size(),true,true);
    if(n!=5) return 4;
    llama_token ids[]={11751,13,248046,198,248045,248068};
    std::vector<unsigned> mem(48u<<20,1u);
    auto forward=[&](int run,int pos,llama_token * tokens,int count) {
        auto batch=llama_batch_get_one(tokens,count);
        Sample a{},b{};
        a.start();
        if(llama_decode(ctx,batch)!=0) throw std::runtime_error("decode");
        llama_synchronize(ctx);
        b.stop();
        if(b.core!=a.core) throw std::runtime_error("CPU changed");
        auto * logits=llama_get_logits_ith(ctx,-1);
        for(int i=0;i<nv;++i) if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite");
        int top=int(std::max_element(logits,logits+nv)-logits);
        if(run>=0) {
            std::ofstream out(prefix+"-"+std::to_string(run)+"-"+std::to_string(pos)+".bin",std::ios::binary);
            if(!out.write((char *)logits,sizeof(float)*nv)) throw std::runtime_error("dump failed");
        }
        printf("%s,%d,%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.2f,%.2f,%.2f,%ld,%ld,%ld,%ld\n",
            mode,a.core,run,pos,count,pos?int(*tokens):-1,top,b.wall-a.wall,b.cpu-a.cpu,
            b.proc-a.proc,b.steal-a.steal,b.queue-a.queue,b.busy-a.busy,b.idle-a.idle,b.irq-a.irq,b.ru.ru_minflt-a.ru.ru_minflt,
            b.ru.ru_majflt-a.ru.ru_majflt,b.ru.ru_nvcsw-a.ru.ru_nvcsw,b.ru.ru_nivcsw-a.ru.ru_nivcsw);
        fflush(stdout);
    };
    puts("mode,core,run,pos,count,input,top,wall,cpu,process,steal,queue,busy,idle,irq,minflt,majflt,voluntary,involuntary");
    for(int run=-1;run<repeats;++run) {
        llama_memory_clear(llama_get_memory(ctx),true);
        forward(run,0,prompt.data(),n);
        for(int i=0;i<(run<0?1:6);++i) forward(run,i+1,ids+i,1);
        probe(mem,run);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
