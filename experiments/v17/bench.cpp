#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
int main(int argc,char ** argv) {
    if(argc!=6) throw std::runtime_error("model.gguf dump_prefix repeats steps threads");
    const char * mode=std::getenv("TC17");
    std::string prefix=argv[2];
    int repeats=std::stoi(argv[3]), steps=std::stoi(argv[4]), threads=std::stoi(argv[5]);
    if(!mode || threads<1 || steps<1 || repeats<1) return 1;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto t=Clock::now();
    auto * model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 2;
    fprintf(stderr,"TCLOAD %s %.6f\n",mode,elapsed(t));
    auto * vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=128;
    cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.offload_kqv=false;
    cp.no_perf=true;
    auto * ctx=llama_init_from_model(model,cp);
    if(!ctx) return 3;
    std::string text="The capital of France is";
    std::vector<llama_token> prompt(128);
    int n=llama_tokenize(vocab,text.data(),text.size(),prompt.data(),prompt.size(),true,true);
    if(n<=0 || n+steps>256) return 4;
    prompt.resize(n);
    auto forward=[&](llama_token * tokens,int count) {
        auto batch=llama_batch_get_one(tokens,count);
        auto start=Clock::now();
        if(llama_decode(ctx,batch)!=0) throw std::runtime_error("decode");
        llama_synchronize(ctx);
        return elapsed(start);
    };
    auto record=[&](int run,int pos,double seconds,int input){
        auto * logits=llama_get_logits_ith(ctx,-1);
        for(int i=0;i<nv;++i) if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite");
        int top=int(std::max_element(logits,logits+nv)-logits);
        if(run==0) {
            std::ofstream out(prefix+"-"+std::to_string(pos)+".bin",std::ios::binary);
            if(!out.write((char *)logits,sizeof(float)*nv)) throw std::runtime_error("dump failed");
        }
        printf("%s,%d,%d,%d,%d,%d,%d,%.9f\n",mode,threads,run,pos,pos?1:n,input,top,seconds);
        fflush(stdout);
        return top;
    };
    puts("mode,threads,run,pos,count,input,top,seconds");
    std::vector<llama_token> ids;
    std::ifstream reference(prefix+".ids");
    int id;
    while(reference>>id) ids.push_back(id);
    for(int run=-1;run<repeats;++run) {
        llama_memory_clear(llama_get_memory(ctx),true);
        int next=record(run,0,forward(prompt.data(),n),-1);
        for(int i=0;i<(run<0?1:steps);++i) {
            if(i==int(ids.size())) ids.push_back(next);
            next=record(run,i+1,forward(&ids[i],1),ids[i]);
        }
    }
    std::ofstream out(prefix+".tokens");
    for(int a:ids) out<<a<<' ';
    out<<'\n';
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
